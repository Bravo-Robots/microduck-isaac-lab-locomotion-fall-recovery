# PPO residual tras caídas laterales

[Vídeo de ambos costados](../evidence/landing/replay.mp4) · [Actor y crítico](../models/landing/landing.pt) · [Resultados por episodio](../evidence/landing/eval.json) · [Código](../lab/landing_ppo.py)

## Prueba principal

En la semilla 981 se ejecutaron 128 caídas por combinación durante siete segundos. La rampa gira sobre X y el desplazamiento exigido es en +X, transversal a la pendiente. Los costados 1 y 2 corresponden a rotaciones iniciales de +1,52 y −1,52 rad respecto a la superficie, con perturbación uniforme de ±0,12 rad. Se conoce la inclinación simulada.

| Costado | Pendiente | Estables al menos 3 s | Superan todo |
|---|---:|---:|---:|
| 1 | +15° | 3 | 1 |
| 1 | −15° | 0 | 0 |
| 2 | +15° | 0 | 0 |
| 2 | −15° | 7 | 1 |

La [referencia plantar](../evidence/landing/baseline/groups.json) logró 6 estables y 0 éxitos entre 512. La nueva combinación de simetría y PPO logró 10 estables y 2 éxitos. La comparación no aísla el efecto de PPO y hay muy pocos éxitos para atribuir una mejora fiable. En la [segunda prueba](../evidence/landing/paired/groups.json), con semilla 1201 y solo las dos configuraciones que habían dado éxitos, pasaron 0/384 del costado 1 y 3/384 del costado 2. El visor mantiene su controlador anterior.

## Qué se ve en el vídeo

La reproducción utiliza las transformaciones PhysX y el renderizador de MuJoCo con una pista ilustrativa. El vídeo muestra los dos éxitos del conjunto principal, seleccionados por resultado, alternancias y estabilidad. No representa una captura RTX en directo ni la frecuencia típica de recuperación.

| Ensayo | Inicio de estabilidad | Avance en 3 s | Alternancias | Deslizamiento medio en carga |
|---|---:|---:|---:|---:|
| 376 | 0,74 s | 6,26 cm | 4 | 2,44 cm/s |
| 399 | 3,10 s | 6,39 cm | 6 | 1,93 cm/s |

Se mantienen los [criterios previos](PLANTAR_TRANSITION.md). El pie libre debe superar 2 mm durante dos muestras consecutivas con apoyo contrario superior a 0,15 N. Se exigen tres cambios de pie, más de 6 cm en tres segundos, media de deslizamiento inferior a 3 cm/s y ninguna recaída posterior. La caja que aproxima la suela estima la velocidad tangencial. Durante todo el intervalo estable los percentiles 95 de velocidad en carga fueron 8,41 y 7,22 cm/s. Superar la prueba no demuestra ausencia de arrastre.

## Entrenamiento

El crítico se inicializa durante 60 pasos sobre 924 primeros aterrizajes registrados, 5 exitosos y 919 fallidos. Los éxitos tienen peso 30. El actor parte de una salida nula. Las dos redes reciben 47 valores normalizados y tienen capas ocultas de 64 y 32 unidades con tanh. La observación incluye posición, orientación, velocidades, articulaciones, cargas, giroscopio y ángulo de rampa. Los episodios sin aterrizaje cuentan como fallos en evaluación y no generan una acción de transición para PPO.

La incorporación conserva el modelo ONNX congelado. En el costado 1 con pendiente positiva se reflejan articulaciones, señales inerciales y apoyos. PPO toma una decisión gaussiana de diez componentes en el primer aterrizaje y conserva esa corrección acotada durante el episodio. Ajusta postura, flexión, zancada, espera y reloj plantar. El controlador de contacto sigue operando a 50 Hz con física a 200 Hz. Sin escrituras de pose durante la marcha.

La versión principal usa semilla 844 y ocho lotes de 256 episodios de 4,3 s. Cada lote actualiza actor y crítico cinco veces con recorte PPO de 0,2. Se optimizan estabilidad, elevaciones alternadas, avance y bajo deslizamiento. Los datos históricos solo inicializan la normalización y el crítico. Las razones de probabilidad se calculan sobre acciones nuevas. La evaluación usa la media determinista de la última iteración.

## Reproducción

Con el [entorno de Isaac Lab](LAB.md), ejecutar desde la raíz. Cada comando reserva su propio directorio en build. Las tareas de VS Code permiten entrenar o evaluar la política principal. Las ejecuciones GPU pueden variar.

```bash
./landing.sh train
./landing.sh baseline
./landing.sh eval
./landing.sh paired
./landing.sh focus
TRACE_DIR=evidence/landing MUJOCO_GL=egl DUCK_FREE=1 DUCK_BALANCE=1 .venv/bin/python -m lab.replay
.venv/bin/python -m unittest discover -s tests -q
```

El modo focus inicia desde los pesos principales y amplía 1,8 veces el margen de corrección. La semilla 455 se usa en seis lotes de 256 episodios de 4,7 s del costado 1 a +15°. Las cuatro entradas de cada contador del historial de este modo son particiones por índice del mismo grupo físico.
En la [evaluación especializada](../evidence/landing/focus/groups.json) con semilla 1605, 8/384 mantuvieron la postura al menos tres segundos y 0/384 completaron la marcha. Se conserva por separado para diagnóstico.
