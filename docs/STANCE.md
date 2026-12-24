# MicroDuck en pendiente transversal de 15°

## Qué se probó

El robot parte tumbado sobre uno de sus dos costados. El objetivo es recuperar la postura y caminar en +X a través de la pendiente durante un episodio de siete segundos. La rampa gira sobre el eje X, con el signo indicado en las tablas. No se ha medido el ascenso frontal. La base queda libre tras el reinicio. El controlador conoce la inclinación simulada y distingue el costado por la orientación medida al inicio.

La incorporación conserva el modelo ONNX congelado y la transición usa el [actor PPO de aterrizaje](LANDING_PPO.md). Los nuevos ajustes se entrenan por entropía cruzada, con parámetros separados para cada combinación de costado y signo. El reloj plantar sigue regulando la fase a 50 Hz sobre física a 200 Hz. El controlador continuo de la etapa anterior queda fuera de esta comparación.

## Selección y pruebas

1. Se exploraron los parámetros de captura y zancada, con una segunda búsqueda que repite cuatro veces cada configuración y ajusta también la incorporación. Una tercera búsqueda incorporó la puntuación de marcha. Cada uno de los 30 candidatos por grupo compitió en una selección de tres rondas de 720 simulaciones. Solo se usaron las semillas 571 a 574 en esta fase.
2. En la semilla 4319 se pasó de 19 a 103 episodios estables y de 2 a 5 éxitos completos entre 1.024 caídas. Se conservan las [trazas](../evidence/stance/eval.npz) y el [resumen](../evidence/stance/support.json).
3. El entrenamiento de marcha sostenida añadió ocho parámetros que se interpolan tras la captura. Se usaron siete lotes de 320 caídas, semilla 811. La [evaluación de desarrollo](../evidence/stance/selection/groups.json) con semilla 5651 dio 13 éxitos frente a 3 en 1.024 caídas. El costado 1 a −15° seguía sin éxitos. Para ese caso se entrenó un perfil específico con 12 lotes de 192 caídas y semilla 813.
4. La combinación se congeló antes de compararla con el controlador PPO de aterrizaje en la semilla 9793. Se repitieron 384 caídas por grupo, con perturbación angular uniforme de ±0,12 rad. Las pruebas automáticas verifican costados, signos y orientación inicial registrada.

## Evaluación con semilla 9793

[Vídeo](../evidence/stance/final/replay.mp4) · [Informe por intento](../evidence/stance/final/eval.json) · [Métricas por pie](../evidence/stance/final/support.json) · [Referencia](../evidence/stance/final/baseline/support.json) · [Pesos](../models/stance/final.json)

![Resultados por costado](../evidence/stance/final/comparison.png)

| Costado y pendiente | Estables ≥ 3 s | Éxitos | Éxitos de referencia |
|---|---:|---:|---:|
| 1, +15° | 110 | 18 | 0 |
| 1, −15° | 216 | 150 | 0 |
| 2, +15° | 77 | 11 | 0 |
| 2, −15° | 35 | 3 | 4 |
| Total | 438 | 182 | 4 |

La mejora se concentra en el costado 1 a −15°. La combinación 2 a −15° pierde un éxito. El vídeo reproduce los registros PhysX de los ejemplos 269 y 639 con mallas de MuJoCo. Se seleccionaron por éxito, alternancias y estabilidad. No es una captura RTX en directo ni una muestra aleatoria.

## Cómo interpretar el deslizamiento

Se exige recuperar la vertical, superar 6 cm en la primera ventana estable de tres segundos, alternar al menos tres veces, elevar el pie libre más de 2 mm durante dos muestras consecutivas con apoyo contrario superior a 0,15 N, mantener la media de deslizamiento en carga bajo 3 cm/s y terminar sin recaídas. La velocidad se estima sobre una caja que aproxima la suela.

Al evaluar todas las muestras erguidas en carga, incluso las de intentos fallidos, la velocidad media estimada bajó de 13,68 a 3,48 cm/s en el pie izquierdo y de 11,60 a 4,59 cm/s en el derecho. El tiempo erguido cambia entre políticas. Estas medias ponderan por muestras, no por episodio. Ninguno de los 182 éxitos se mantuvo por debajo o en 3 cm/s en cada muestra durante todo el intervalo estable. El informe conserva el percentil 95 y la mayor racha por pie sobre ese umbral en muestras de 20 ms.

## Ajuste de los cuatro perfiles

Se entrenaron ocho lotes de 384 episodios completos con cuatro repeticiones por configuración y semilla 977. Se guardó la última iteración por separado. La primera ejecución del selector terminó sin generar la selección por depender de archivos de una fase anterior. Se corrigió esa dependencia y se añadió una comprobación explícita de finalización. Después se compararon las ocho iteraciones y el perfil inicial en tres rondas de 720 simulaciones con semilla 978. La semilla 6207 se reservó para contrastar esos resultados.

| Controlador | Estables | Éxitos de 1.536 |
|---|---:|---:|
| Perfil inicial | 455 | 162 |
| Última iteración | 512 | 326 |
| Selección por grupo | 546 | 344 |

[Vídeo de la selección](../evidence/stance/polished/replay.mp4) · [Informe de la selección](../evidence/stance/polished/support.json) · [Última iteración](../evidence/stance/last-epoch/support.json) · [Perfil inicial](../evidence/stance/polished/baseline/support.json)

Se registraron 36, 222, 85 y 1 éxitos en el orden de la primera tabla. Es una mejora global con una limitación clara en el costado 2 a −15°. La prueba adicional se diseñó para esas dos combinaciones más débiles, sin modificar los perfiles 1 a −15° y 2 a +15°.

## Reproducción

Usar el [entorno de Isaac Lab](LAB.md) desde la raíz. Cada ejecución crea una carpeta nueva en build. Las rutas de entrenamiento posteriores parten de los pesos archivados de la etapa anterior. Las simulaciones GPU pueden variar.

| Comando | Función |
|---|---|
| `./stance.sh train` | Calibrar captura, marcha sostenida y perfil específico |
| `./stance.sh eval` y `./stance.sh baseline` | Comparación con semilla 9793 |
| `./stance.sh polish` | Afinar los cuatro perfiles y seleccionar por grupo |
| `./stance.sh polished`, `./stance.sh latest` y `./stance.sh reference` | Comparación con semilla 6207 |
| `./stance.sh settle` | Entrenar los dos perfiles más débiles y repetir la selección |
| `./stance.sh settled` y `./stance.sh control` | Comparación con semilla 7609 |

Para auditar los archivos sin arrancar el simulador, ejecutar `.venv/bin/python -m unittest discover -s tests -q`. Para reproducir el vídeo de la semilla 6207 ejecutar `TRACE_DIR=evidence/stance/polished MUJOCO_GL=egl DUCK_FREE=1 DUCK_BALANCE=1 .venv/bin/python -m lab.replay`.

## Comprobación de los dos perfiles más débiles

Se reentrenaron solo 1 a +15° y 2 a −15° con semilla 3301. Durante seis lotes se ajustaron la incorporación y la captura. A continuación se congelaron los parámetros de incorporación y se aumentó la duración a 4,5 y 7 s. Cada candidato se probó con cuatro caídas independientes. La selección de la semilla 3302 incluyó el controlador de partida y las siete iteraciones posteriores a la fase de captura. Las otras dos combinaciones conservan sus pesos.

La nueva prueba usa la semilla 7609, con 384 intentos por combinación. La referencia en esta comparación es el ajuste de los cuatro perfiles, no el actor de aterrizaje original. El vídeo de esta fase contiene un ejemplo por combinación, elegido primero por éxito, después por número de alternancias y finalmente por duración estable.

| Comando | Función |
|---|---|
| `./stance.sh settle` | Reentrenar y evaluar los dos perfiles más débiles |
| `./stance.sh settled` | Evaluar la selección guardada |
| `./stance.sh control` | Evaluar el controlador de partida de esta fase |

Las cifras de las distintas semillas no deben sumarse como una única tasa de éxito. Las pruebas comparan parejas de controladores con los mismos estados iniciales. La métrica de estabilidad admite que el robot se caiga antes de encontrar una ventana estable. La condición de no recaída se aplica desde esa ventana hasta el final de los siete segundos.

[Vídeo de las cuatro combinaciones](../evidence/stance/settled/replay.mp4) · [Informe por episodio](../evidence/stance/settled/eval.json) · [Comparación emparejada](../evidence/stance/settled/paired.json) · [Deslizamiento por pie](../evidence/stance/settled/support.json)

![Resultados por costado tras la especialización](../evidence/stance/settled/comparison.png)

| Grupo | Estables | Éxitos anteriores | Éxitos actuales |
|---|---:|---:|---:|
| 1, +15° | 110 | 47 | 78 |
| 1, −15° | 255 | 210 | 210 |
| 2, +15° | 101 | 78 | 78 |
| 2, −15° | 111 | 3 | 1 |
| Total | 577 | 338 | 367 |

El balance emparejado es de 68 éxitos nuevos y 39 perdidos. En el costado 2 a −15° el vídeo muestra el único éxito de 384 intentos. No se debe interpretar como una maniobra fiable. En las 367 marchas válidas hubo al menos una muestra en carga por encima de 3 cm/s durante el intervalo estable. El visor RTX no se ha modificado.

## Diagnóstico del costado 2 a −15°

El ajuste adicional mantiene la incorporación y busca una zancada constante para ese grupo con nueve lotes completos de 160 caídas, semilla 3303. La ejecución se interrumpió antes de guardar el décimo lote y se evaluó el noveno. La prueba específica usa 384 caídas nuevas con semilla 8071. Los comandos `./stance.sh specialist`, `./stance.sh specialist-test` y `./stance.sh specialist-control` permiten entrenar, repetir la prueba y reproducir la referencia.

En la semilla 8071, ambos controladores terminaron con 0 éxitos de 384. En los episodios estables, la mediana de avance del especialista llegó a 12 cm, con 4,14 cm/s de deslizamiento medio en carga. Se mantuvo el límite de 3 cm/s.

## Ritmo y longitud de paso

Se probaron 32 combinaciones en tres rondas de 320 episodios (semilla 3304). La [prueba específica](../evidence/stance/cadence/paired.json) con semilla 9017 dio 91 casos estables y 2 éxitos completos frente a 86 y 1 con el especialista. Se perdieron los resultados positivos de la referencia y se ganaron dos casos distintos. Es una diferencia insuficiente para concluir que mejora la fiabilidad.

Para repetir la búsqueda se usa `./stance.sh cadence`. Para comparar los pesos guardados se usan `./stance.sh cadence-test` y `./stance.sh cadence-control`. La prueba de los cuatro grupos con ese ajuste se ejecuta con `./stance.sh release`. Reutiliza la semilla 7609 para comparar, por lo que no es una validación independiente.

En la [comparación completa](../evidence/stance/release/paired.json), ambos perfiles lograron 367 éxitos de 1.536. Con el cambio de ritmo se redujeron los episodios estables de 577 a 558. Solo cambió el resultado de dos caídas del costado 2 a −15°, una a favor y otra en contra. Se conserva `settled.json` como referencia experimental.
