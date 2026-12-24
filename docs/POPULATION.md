# Recuperación lateral con marcha en pendiente transversal

[Vídeo de cuatro éxitos seleccionados](../evidence/population/replay.mp4) · [Auditoría](../evidence/population/reliability.json) · [Comparación emparejada](../evidence/population/paired.json) · [Perfiles](../models/population/stance.json)

Se mantiene la [prueba de siete segundos](STANCE.md), con la base libre y la pendiente conocida. El objetivo es avanzar en +X a través de la rampa. El vídeo reproduce transformaciones de PhysX con las mallas y cámara de MuJoCo. La selección de un éxito por condición no representa la frecuencia de caídas.

## Prueba emparejada con semilla 4203

| Costado y pendiente | Referencia | Nuevo perfil | Estables ≥ 3 s | Éxitos sin 5 muestras seguidas de arrastre | Éxitos estrictos |
|---|---:|---:|---:|---:|---:|
| 1, +15° | 71 | 119 | 187 | 18 | 0 |
| 1, −15° | 219 | 216 | 272 | 4 | 0 |
| 2, +15° | 74 | 74 | 97 | 0 | 0 |
| 2, −15° | 1 | 13 | 126 | 11 | 0 |
| Total | 365 | 422 | 682 | 33 | 0 |

Cada fila tiene 384 caídas. Se verifican costado, inclinación y orientación inicial de las parejas. La referencia es el modelo anterior `settled.json`. En el costado 2 a −15° se conserva el único éxito inicial y se ganan doce. En el costado 1 a −15° se pierden cinco y se ganan dos. La comparación solo cubre la perturbación inicial de balanceo de ±0,12 radianes. No acredita ascenso frontal ni transferencia a hardware.

La prueba original exige más de 6 cm de avance en tres segundos, al menos tres alternancias con separación del suelo, deslizamiento medio en carga inferior a 3 cm/s y estabilidad hasta el final. La auditoría adicional revisa todo el intervalo estable desde su inicio hasta el final. Cuenta por pie las muestras consecutivas con carga superior a 0,15 N y velocidad tangencial estimada mayor de 3 cm/s a 50 Hz. La columna estricta excluye incluso un pico aislado. Por debajo de ese umbral aún puede existir movimiento. Las velocidades se estiman en el vértice inferior del colisionador del pie.

## Reproducción

- `./population.sh` ejecuta 12 generaciones de 32 perfiles por grupo con ocho réplicas, semilla 4201. Intercambia parámetros entre configuraciones reflejadas y muta por separado incorporación, arranque y marcha sostenida. Cuatro rondas de selección con semilla 4202 eliminan candidatos antes de comparar con la referencia.
- `./stance_ppo.sh build/repeat-ppo models/population/stance.json` entrena un actor residual de ocho salidas después del aterrizaje. Usa 256 entornos durante 12 lotes con semilla 4204. Penaliza las velocidades en carga y duplica la recompensa, incluidas las penalizaciones, del costado 2 a −15°. La prueba con semilla 4203 permite comparar variantes en desarrollo.
- `.venv/bin/python -m lab.reliability evidence/population` recalcula las métricas desde las trazas. La simulación requiere Isaac Lab y CUDA. La gráfica usa Matplotlib del entorno de Isaac Lab.

## Entrenamiento continuo

El proceso `.venv/bin/python -m lab.continuous` usa las condiciones anteriores y añade una bonificación por evitar el deslizamiento prolongado. Cada ronda cambia las tres semillas. La búsqueda evolutiva conserva el actor PPO de aterrizaje congelado. El actor residual de marcha se evalúa por separado. Los perfiles se sustituyen por grupo solo si mejora la puntuación conjunta sin bajar los recuentos de éxitos originales ni estrictos. Cada promoción requiere nuevas pruebas.

El estado local está en `build/continuous/current.json`. Cada `round-*.json` conserva los pesos seleccionados, las semillas y los resultados de ambos modelos. Las trazas intermedias se descartan al cerrar cada ronda. Se conservan las trazas de las validaciones que cumplen el objetivo. La regla de parada exige dos pruebas consecutivas de los mismos pesos con el extremo inferior del intervalo Wilson del 95 % al menos en 90 % de éxito estricto en los cuatro grupos. Es una regla operativa por grupo, sin corrección por evaluaciones repetidas. No garantiza convergencia.


## Resultado del actor residual de marcha

Los [12 lotes de PPO](../models/population/step.json) aportaron 501.575 transiciones posteriores al aterrizaje. En la [prueba emparejada](../evidence/population/ppo/paired.json), el resultado bajó de 422 a 383 éxitos, con 103, 187, 82 y 11 por grupo en el orden de la tabla. El costado 2 a +15° mejoró en ocho casos netos y el costado 2 a −15° perdió dos. Hubo 637 episodios estables y cero éxitos estrictos. Se conservan los [pesos experimentales](../models/population/step.pt) fuera del controlador continuo.

## Primer ciclo continuo

En la semilla 5005 se compararon los [perfiles anteriores](../evidence/population/round1/baseline/reliability.json) y el [candidato](../evidence/population/round1/reliability.json). Los éxitos pasaron de 442 a 507, pero los éxitos sin cinco muestras consecutivas de arrastre bajaron de 42 a 35. El candidato logró 189, 211, 96 y 11 éxitos en el orden de la tabla. En el costado 2 a −15° se mantuvieron 11 éxitos y los casos sin arrastre prolongado pasaron de 7 a 9. Ningún episodio pasó la prueba estricta. El [vídeo](../evidence/population/round1/replay.mp4) muestra un éxito seleccionado por grupo. Se guardó la [selección por grupo](../models/population/round-1.json). El comando `.venv/bin/python -m lab.progress` muestra los resultados locales más recientes.

## Segunda ronda y refuerzo del costado 2 a −15°

La semilla 5008 dio 512 éxitos con el controlador anterior y 584 con el candidato. Los éxitos sin cinco muestras consecutivas de arrastre pasaron de 29 a 130. En el costado 2 a −15° ambos llegaron a 11 éxitos y el candidato bajó de 9 a 8 sin arrastre prolongado. Se conservaron los perfiles anteriores de ambas pendientes negativas. Los resultados del candidato y la combinación seleccionada son distintos. Ninguna de las dos políticas evaluadas obtuvo éxitos estrictos.

[Resultados emparejados](../evidence/population/round2/paired.json) · [Auditoría del candidato](../evidence/population/round2/reliability.json) · [Pesos seleccionados](../models/population/round-2.json)

Desde la ronda 3, el modo `clean` añade 512 entornos con pendiente negativa y caída desde el segundo costado a los 1.024 habituales. Cada generación de entrenamiento asigna 24 caídas por candidato al grupo prioritario y 8 a cada uno de los otros tres. La selección también usa esta distribución. La evaluación permanece equilibrada en 384 casos por grupo. La puntuación de apoyo considera solo las muestras en carga y también alcanza los intentos estables fallidos, ponderada por avance y alternancia. Es un cambio de entrenamiento. No modifica las pruebas de éxito.

Los resultados corresponden a dinámica PhysX en Isaac Lab. El renderizador de repeticiones usa las mallas y cámaras de MuJoCo con las transformaciones registradas. Validar la transferencia a MuJoCo requiere ejecutar el controlador con contactos y dinámica propios de ese motor.
