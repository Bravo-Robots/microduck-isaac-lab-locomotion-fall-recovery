# Transición desde el suelo con realimentación plantar

## Diseño

El entrenamiento comienza con MicroDuck sobre un costado. La política congelada de incorporación y el controlador previo actúan hasta detectar carga total superior a 0,55 N, altura superior a 9,9 cm, cosenos vertical y normal superiores a 0,90 y 0,92 y velocidad angular inferior a 5 rad/s. La transición recibe el estado físico en ese instante. No se recoloca el robot ni se borran las velocidades al comenzar a caminar.

La especialización se aplica a aterrizajes mirando hacia −X en una pendiente transversal de −15°. Es la orientación observada en los ocho casos laterales estables del ensayo anterior. Se conoce la inclinación simulada. Las demás condiciones mantienen la marcha previa. El avance exigido sigue siendo en +X, lo que supone caminar hacia atrás tras el giro. El experimento no mide una subida frontal.

A 50 Hz se filtra la diferencia de carga derecha menos izquierda dividida por la carga total. En el primer medio ciclo se acelera el movimiento si el apoyo derecho soporta más peso. En el segundo se invierte el signo. El reloj queda detenido por debajo o en 0,15 N de carga total, se reinicia al perder la postura y modula la velocidad entre 0,45 y 1,45 veces la nominal mientras avanza. Es una corrección continua de fase. No garantiza por sí sola el despegue de la suela.

Se ajustan por entropía cruzada doce parámetros articulares, la espera, la interpolación, la frecuencia y la ganancia de carga. El primer bloque usa 256 entornos durante ocho generaciones de 4,2 s y perturbaciones de ±0,08 rad. Se comparan variantes de siete segundos con ±0,12 rad. La variante de marcha sostenida añade dos parámetros para modificar amplitud y postura entre 2,4 y 3,1 s tras la captura.

## Evidencias

El archivo landing.npz guarda en state la posición local, cuaternión XYZW, seis velocidades de base, catorce posiciones y catorce velocidades articulares, dos cargas, giroscopio y pendiente en radianes del primer aterrizaje. Una fila nula indica que no se detectó. En clock se registran fase acumulada, incremento y activación de la rama especializada. La orden del índice i usa la lectura del paso físico anterior. eval.npz y eval.json conservan todas las trayectorias y sus veredictos.

Se mantienen los [criterios del currículo](CURRICULUM.md). Se exige avance superior a 6 cm en la primera ventana estable de tres segundos, al menos tres alternancias con despeje superior a 2 mm, velocidad media bajo carga inferior a 3 cm/s y ausencia de recaída hasta el final. El indicador de deslizamiento es una estimación del contacto en la caja de la suela.

## Resultado de siete segundos

| Prueba | Estables ≥ 3 s | Superan todo |
|---|---:|---:|
| Caídas laterales, semilla 237, ambas inclinaciones | 2/256 | 1/256 |
| Inicio de pie, semilla 237 | 53/128 | 3/128 |
| Solo costado 2 y −15°, semilla 672 | 29/384 | 3/384 |

La referencia con semilla 237 daba 8/256 estables y 0/256 completos desde caída. Ahora hay un éxito completo pero menos recuperaciones estables. El único éxito lateral del conjunto mixto corresponde al costado 2 en −15°. No hay evidencia de fiabilidad general ni de recuperación desde el otro costado. La prueba específica usa otra distribución y se informa aparte. El visor conserva la versión previa.

En el [vídeo](../evidence/contact/replay.mp4) se muestran dos casos destacados, seleccionados por éxito, alternancias y estabilidad. El 41 inició su ventana estable a los 0,72 s, avanzó 8,06 cm en tres segundos con doce alternancias y 2,58 cm/s de velocidad media bajo carga. Después avanzó otros 6,70 cm. El segundo ejemplo empieza de pie. Las imágenes reproducen transformaciones PhysX con las mallas de MuJoCo, sin volver a simular la dinámica. La cámara y el suelo son ilustrativos. No es vídeo RTX en directo.

El primer ajuste corto obtuvo 18 éxitos en 2048 episodios de entrenamiento y ninguno desde caída en la validación mixta de siete segundos. La búsqueda de cuatro generaciones sin acortar la zancada tampoco dio éxitos durante el entrenamiento. La variante con reducción manual al 50 % y corrección de −0,015 rad obtuvo 1/384 en la prueba específica con semilla 512. La versión seleccionada aprendió ambos parámetros en cinco generaciones de 256 entornos con semilla 155, con dos éxitos durante la búsqueda. Se conservan los [pesos](../models/contact/), el [informe mixto](../evidence/contact/eval.json) y el [informe específico](../evidence/contact/side/eval.json).

## Ejecución

Desde la raíz, con el [entorno Isaac Lab](LAB.md) y GPU CUDA, cada ejecución crea un directorio distinto en build. Los resultados pueden variar con el motor físico.

```bash
./contact.sh train
./contact.sh eval
./contact.sh side
./contact.sh taper
TRACE_DIR=evidence/contact MUJOCO_GL=egl DUCK_FREE=1 DUCK_BALANCE=1 .venv/bin/python -m lab.replay
.venv/bin/python -m unittest discover -s tests -q
```

Las tareas de VS Code «Entrenar transición plantar» y «Evaluar transición plantar» ejecutan los dos primeros comandos.
