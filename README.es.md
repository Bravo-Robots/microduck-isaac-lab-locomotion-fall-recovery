# MicroDuck en Isaac Lab · Aprendizaje de marcha bípeda y recuperación de caídas en rampas de 15°

**Autor** · [Bravo Robots](https://github.com/Bravo-Robots)

**[Ronda 47](docs/ANTICIPATION.md)** · En el costado 2 a −15°, el candidato completó 129 de 384 ensayos de marcha. Solo 20 pasaron sin arrastre prolongado y ninguno superó el criterio estricto. El vídeo y la evaluación de abajo corresponden a la ronda 5.

MicroDuck parte tumbado sobre uno de sus costados. Debe levantarse con la base libre, transferir el peso entre los pies y avanzar a través de una pendiente transversal. Isaac Lab mide la carga de cada pie con PhysX a 200 Hz. El controlador actúa a 50 Hz.

[![Recuperación lateral de MicroDuck](evidence/snapshot/preview.jpg)](evidence/snapshot/replay.mp4)

[Vídeo de cuatro casos seleccionados](evidence/snapshot/replay.mp4) · [Métricas por condición](evidence/snapshot/reliability.json) · [Resultados de cada caída](evidence/snapshot/eval.json) · [Perfiles evaluados](models/population/round-5.json)

## Evaluación independiente de la ronda 5

Semilla 6025, 384 caídas por condición, siete segundos por intento. Se registraron 923 episodios con al menos tres segundos de estabilidad. De ellos, 659 superaron la prueba de marcha (42,9 % del total). Los vídeos reproducen poses de PhysX con las mallas y cámara de MuJoCo. La física de esta prueba corresponde a Isaac.

| Costado y pendiente | Estables | Marcha válida | Válidas sin arrastre prolongado |
|---|---:|---:|---:|
| 1, +15° | 264 | 217 | 78 |
| 1, −15° | 327 | 261 | 117 |
| 2, +15° | 178 | 157 | 0 |
| 2, −15° | 154 | 24 | 15 |

La prueba exige más de 6 cm de avance en tres segundos, tres alternancias de pie, velocidad media de deslizamiento en carga inferior a 3 cm/s y equilibrio hasta el final. El arrastre prolongado exige cinco muestras consecutivas por encima de ese umbral en el mismo pie. **Ningún ensayo superó el criterio estricto de cero picos.** El robot conoce el ángulo de la rampa. El ascenso frontal y la transferencia a hardware quedan sin validar.

## Reproducir y entrenar

Linux, GPU NVIDIA y un entorno Isaac Lab con Isaac Sim 5.1 y Python 3.11. El lanzador busca el intérprete en `~/env_isaaclab/bin/python`. Se puede configurar mediante `ISAAC_PYTHON`. El entorno auxiliar de Python 3.12 incluye la preparación del robot y la reproducción de resultados. La carpeta contiene todos los recursos locales necesarios.

```bash
unset PYTHONPATH
uv sync --frozen
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -m lab.reliability evidence/snapshot
./evaluate.sh
```

En VS Code, Ctrl+Mayús+B evalúa la ronda 5. Cada ejecución crea una carpeta nueva en `build`. Para entrenar desde la ronda 5 con más caídas del segundo costado a −15°, ejecuta `./population.sh build/experiment-01 6100 models/population/round-5.json clean` con un directorio nuevo. La [guía de entrenamiento](docs/POPULATION.md) explica la selección, PPO y el criterio de parada. El [visor RTX](docs/RTX.md) es una demostración separada con su propio controlador.

[Licencia del código](LICENSE) · [Procedencia y condiciones de modelos y recursos](THIRD_PARTY.md)

## Continuar el entrenamiento

La [selección de la ronda 47](evidence/anticipation/round-47.json) se incorporó como punto de partida para la siguiente campaña. En una instalación nueva, `.venv/bin/python -m lab.continuous` toma esos pesos como punto de partida y escribe exclusivamente en `build/continuous` de esta copia. Este proceso consume GPU hasta cumplir el criterio de parada o interrumpirse. Consulta el avance con `.venv/bin/python -m lab.progress`. Para evitar competir por memoria de GPU, ejecuta una sola campaña por equipo.

## Historial de experimentos

Las secciones siguientes documentan campañas previas con otras semillas y controladores.

## Entrenamiento continuo a 15°

[Resultados y reproducción](docs/POPULATION.md) · [Vídeo de éxitos seleccionados](evidence/population/replay.mp4) · [Auditoría de arrastre](evidence/population/reliability.json)

Con la semilla 4203, los nuevos perfiles superaron 422 de 1.536 pruebas frente a 365 del control. En el costado 2 a −15° pasaron de 1 a 13 de 384. Ninguna marcha cumplió el criterio estricto de deslizamiento. La recuperación sigue en desarrollo.

![Ensayo emparejado](evidence/population/comparison.png)

## Recuperación en ambos costados a 15°

[Vídeo de las cuatro combinaciones](evidence/stance/settled/replay.mp4) · [Entrenamiento y límites](docs/STANCE.md) · [Pesos](models/stance/settled.json) · [Resultados por episodio](evidence/stance/settled/eval.json)

En la semilla 7609, 367 de 1.536 episodios superaron la prueba completa. El vídeo muestra un éxito seleccionado por grupo. La recuperación sigue siendo experimental y persisten picos de deslizamiento.

![Comparación por costado](evidence/stance/settled/comparison.png)

## Corrección continua a 50 Hz en Isaac Lab

[Vídeo con telemetría](evidence/step50/refined/paired/replay.mp4) · [Comparativa y reproducción](docs/STEP50.md) · [Pesos experimentales](models/step50/refined/step.pt)

La corrección continua no mejoró de forma consistente la marcha desde ambos costados. El visor conserva su controlador anterior.

## PPO residual desde ambos costados a 15°

[Vídeo de los dos éxitos](evidence/landing/replay.mp4) · [Resultados y límites](docs/LANDING_PPO.md) · [Política](models/landing/landing.pt)

La prueba principal registró 2 éxitos en 512 caídas, uno por costado. La recuperación sigue siendo experimental y persisten picos de deslizamiento.

## Transición con sensores plantares en Isaac Lab

[Vídeo](evidence/contact/replay.mp4) · [Método y resultados](docs/PLANTAR_TRANSITION.md) · [Pesos](models/contact/contact.json)

Primer éxito completo tras una caída en pendiente transversal de 15°. El controlador sigue siendo experimental, con 1/256 éxitos laterales en el conjunto mixto.

## Currículo de locomoción a 15°

[Resultados y reproducción](docs/CURRICULUM.md) · [Vídeo](evidence/curriculum/replay.mp4) · [384 ensayos](evidence/curriculum/eval.json)

La marcha aislada superó 137 de 256 ensayos. La secuencia desde caída lateral sigue pendiente con 0 de 256 éxitos.

## Isaac Lab · PPO con sensores plantares

[Entrenamiento y resultados](docs/LAB.md) · [Actor experimental](models/ppo/transfer.pt) · [96 ensayos a 15°](evidence/ppo/transfer.json)

Dos entrenamientos con 256 entornos paralelos mejoraron el equilibrio de salida en una variante. La recuperación lateral con marcha sin arrastre sigue sin validarse.

## Marcha en pendientes y cadencia del visor

[Resultados, límites y reproducción](docs/SLOPE.md) · [Pruebas de tres segundos](evidence/slope-audit-long.json) · [Medición RTX con ventana](evidence/rtx-paced-metrics.json)

En dos caídas transversales a 10° MicroDuck sostuvo la marcha durante tres segundos. A 15° sigue pendiente conseguir apoyo alterno. En el ensayo de 20 segundos el visor presentó 30,30 FPS sin intervalos superiores a 50 ms.

## Ajuste por refuerzo en PhysX y visor SDL

[Demostración RTX sobre suelo plano](evidence/rtx-contact.mp4) · [Resultados y reproducción](docs/CONTACT.md) · [Política residual](models/contact.json) · [22 ensayos](evidence/terrain-adapted.json) · [Rendimiento con ventana](evidence/rtx-display-metrics.json)

## RTX desacoplado y recuperación en condiciones difíciles

[Vídeo del visor](evidence/stream.mp4) · [Pruebas físicas](evidence/stress.json) · [Arquitectura, resultados y límites](docs/STREAM.md)

Ejecuta `DUCK_SEED=73 ./balance.sh --stream --angle 45 --ready` y pulsa Espacio. Usa `./balance.sh --stress` para evaluar pendientes, paredes y dos impactos consecutivos.

## Recuperación multidireccional en PhysX

[Ver maniobra de 7 s](evidence/diagonal-rise.mp4) · [Circuito RTX](evidence/diagonal.mp4) · [Pruebas y visor adaptativo](docs/DIRECTIONS.md)

Ejecuta `DUCK_SEED=73 ./balance.sh --angle 45 --ready` y pulsa Espacio. En suelo plano se recuperaron las 44 caídas observadas en 48 ensayos con 24 direcciones.

## Isaac Sim · Equilibrio y recuperación con RL

[![MicroDuck se levanta y reanuda la navegación](evidence/rise.jpg)](evidence/rise.mp4)

Ejecuta `DUCK_SEED=73 ./balance.sh --push --ready` y pulsa Espacio. Tras un impulso físico, la política preentrenada `alpha_stand` controla la reincorporación. Al recuperar el equilibrio, MicroDuck reinicia el seguimiento RGB-D y vuelve a elegir una trayectoria. Usa `./balance.sh --ready` para navegar sin empujón de prueba.

[Maniobra en 8 segundos](evidence/rise.mp4) · [Recorrido](evidence/balance.mp4) · [Métricas](evidence/balance-metrics.json) · [Cómo funciona y límites](docs/BALANCE.md)

## Isaac Sim · Marcha sin asistencia y balones dinámicos

[![MicroDuck calculando una ruta entre la rampa y un balón](evidence/free-cross.jpg)](evidence/free.mp4)

Con Isaac Sim 5.1 instalado ejecuta `./free.sh --ready`. Pulsa Espacio para iniciar y F para ver la pista. Los 14 motores mueven el robot sin sujeción al mundo. Cada partida genera tres lanzamientos de balón con parámetros aleatorios. El visor muestra las siete trayectorias, la decisión actual y la velocidad observada por la cámara.

[Tres cruces en 12 segundos](evidence/free-highlights.mp4) · [Vídeo a 20 FPS](evidence/free.mp4) · [Guía y límites](docs/FREE.md) · [Semilla 42](evidence/free-metrics.json) · [Semilla 73](evidence/free73-metrics.json)

## Isaac Sim · Circuito de entrenamiento con asistencia

[![MicroDuck en el circuito](evidence/training.jpg)](evidence/training.mp4)

Ejecuta `./physx.sh --ready` con Isaac Sim 5.1. Espacio inicia la marcha y **F** abre la pista a pantalla completa. Tres balones atraviesan el recorrido en sentidos alternos. La cámara RGB-D sigue los cruces mientras MicroDuck elige entre siete trayectorias.

[Vídeo Full HD](evidence/training-hd.mp4) · [Panel RGB-D](evidence/training.mp4) · [Diseño y reproducción](docs/COURT.md) · [Métricas](evidence/training-metrics.json)

## Isaac Sim · MicroDuck entre peatones

Dos deportistas cruzan la pista. MicroDuck observa con la cámara RGB-D de la cabeza, cede el paso y rodea una caja y un balón. En el segundo circuito una deportista se detiene delante del robot. MicroDuck retrocede, espera y vuelve a avanzar.

[![MicroDuck con deportistas en la pista](evidence/athletes/crossing.jpg)](evidence/physx.mp4)

La articulación y los contactos se calculan en PhysX. Una junta externa asiste al tronco y la marcha usa un ciclo calibrado previamente. Con Isaac Sim 5.1 instalado ejecuta `./physx.sh --blocked --ready` y pulsa **Espacio**.

[Vídeo del cruce](evidence/physx.mp4) · [Vídeo del bloqueo](evidence/physx-blocked.mp4) · [Cámara y física](docs/PHYSX.md) · [Métricas](evidence/physx-metrics.json) · [Atletas](evidence/athletes/)

## Isaac Sim RTX · Obstáculos móviles

MicroDuck estima el movimiento de dos postes con una cámara RGB-D en la cabeza. Recalcula siete trayectorias a 5 Hz. Isaac Sim genera los sensores y el gimnasio. MuJoCo ejecuta la marcha ONNX y los contactos. En cuatro escenarios de desarrollo hubo tres llegadas y una parada por tiempo agotado, sin contactos.

[![MicroDuck en el gimnasio RTX](evidence/rtx.jpg)](evidence/rtx.mp4)

Ejecuta `./rtx.sh --ready` con Isaac Sim 5.1 instalado. Pulsa **Espacio** para iniciar.

[Vídeo](evidence/rtx.mp4) · [Instalación, arquitectura y límites](docs/RTX.md) · [Métricas](evidence/rtx-benchmark.json) · [Registro de decisiones](evidence/rtx.json)
