# Corrección continua de la marcha en Isaac Lab

[Vídeo de diagnóstico](../evidence/step50/paired/replay.mp4) · [Código PPO](../lab/step_ppo.py) · [Pesos](../models/step50/step.pt) · [Comparativa principal](../evidence/step50/comparison.json) · [Prueba adicional](../evidence/step50/paired/comparison.json)

## Control y entrenamiento

Se conserva la política de incorporación y se congela la [red de aterrizaje](LANDING_PPO.md). A partir del apoyo, un actor neuronal corrige ocho consignas articulares cada 20 ms de simulación. El paso físico es de 5 ms. Los 50 Hz describen el reloj simulado, sin implicar una frecuencia de imagen ni una latencia medida en el visor.

La entrada de 57 valores reúne gravedad, normal de rampa, giroscopio, posiciones y velocidades articulares, fuerzas, altura y velocidad de las suelas, fase, altura y velocidad de la base y corrección anterior. Dos capas de 96 y 64 unidades alimentan el actor. El crítico tiene la misma arquitectura interna. La salida pasa por tanh, se filtra con peso 0,28 para la medición nueva y se limita a ±0,035 rad. Se anula al perder la postura de control.

El primer entrenamiento usa 256 entornos paralelos, ocho lotes de 4,4 s y semilla 2077. Hubo 56 594 transiciones activas. PPO emplea recorte de 0,2, cuatro pasadas por lote y estimación generalizada de ventaja con descuento 0,99 y λ de 0,95. La recompensa favorece mantenerse en pie, avanzar y descargar un pie con el contrario apoyado. Penaliza de forma cuadrática la velocidad tangencial estimada bajo carga y la magnitud de las correcciones. El ajuste posterior parte de esos pesos durante cinco lotes de siete segundos y semilla 2078. Refuerza el avance con baja velocidad del apoyo y penaliza superar 3 cm/s.

## Validación

El protocolo conserva la orientación inicial registrada, el costado y el signo de inclinación de cada caso de referencia. Los episodios duran siete segundos. La prueba principal usa 128 arranques por combinación de costado y pendiente transversal de ±15° con semilla 981. La adicional usa 384 desde el costado 1 a +15° y 384 desde el costado 2 a −15° con semilla 1201. No evalúa una subida frontal. Ambas semillas ya se han usado para comparar variantes, por lo que no constituyen una prueba ciega de generalización.

Se exige estabilidad durante tres segundos, más de 6 cm de avance en esa ventana, tres alternancias con despeje de más de 2 mm durante dos muestras consecutivas y carga contraria por encima de 0,15 N, deslizamiento medio inferior a 3 cm/s y ninguna recaída posterior.

| Política | Estables de 512 | Éxitos de 512 | Estables de 768 | Éxitos de 768 |
|---|---:|---:|---:|---:|
| Solo aterrizaje | 10 | 2 | 29 | 3 |
| Continua inicial | 12 | 0 | 32 | 3 |
| Continua ajustada | 9 | 0 | 38 | 5 |

El ajuste sumó 49 701 transiciones nuevas. Sus cinco éxitos fueron del costado 2 a −15°. El [vídeo del ajuste](../evidence/step50/refined/paired/replay.mp4) muestra el ensayo 354, que retrocedió 1,13 cm, y el 195, que avanzó 8,71 cm con nueve alternancias y 1,68 cm/s de deslizamiento medio. Son ejemplos seleccionados, uno de cada costado. Se reproducen las transformaciones PhysX con las mallas de MuJoCo, sin renderizado RTX en directo.

La [auditoría principal del ajuste](../evidence/step50/refined/comparison.json) agrupa todas las muestras erguidas con control activo y carga superior a 0,15 N, incluidas las recuperaciones fallidas. El 51,8 % de esas muestras en el pie izquierdo y el 47,2 % en el derecho superaron 3 cm/s. Los percentiles 95 fueron 54,16 y 68,20 cm/s. Los impactos y pérdidas de equilibrio contribuyen a esos valores. La caja que aproxima la suela estima velocidad tangencial y no permite certificar ausencia de arrastre. La [auditoría adicional](../evidence/step50/refined/paired/comparison.json) se publica por separado porque cambia la distribución de caídas.

## Comprobación adicional con semilla nueva

Antes de evaluar la semilla 3297 se fijó una variante híbrida que habilita las correcciones continuas únicamente cuando el sensor identifica el costado 2 en pendiente negativa. Se compara con el controlador anterior en 192 simulaciones por combinación, 768 por política.

En la [prueba con la nueva semilla](../evidence/step50/blind/comparison.json), la política anterior mantuvo la postura tres segundos en 19 casos y superó 1. La híbrida mantuvo la postura en 16 y no completó la secuencia en ninguno. No se despliega ninguna de las dos variantes continuas en el visor. Se conservan los pesos y trazas con fines experimentales.

## Reproducción desde la raíz

Con el [entorno de Isaac Lab](LAB.md), cada ejecución escribe en un directorio nuevo dentro de build. Los resultados físicos pueden variar entre ejecuciones. Las tareas de VS Code cubren entrenamiento y evaluación iniciales.

```bash
./step50.sh train
./step50.sh eval
./step50.sh paired
./step50.sh refine
./step50.sh refined
./step50.sh refined-paired
./step50.sh blind
TRACE_DIR=evidence/step50/refined/paired MUJOCO_GL=egl DUCK_FREE=1 DUCK_BALANCE=1 .venv/bin/python -m lab.replay
.venv/bin/python -m unittest discover -s tests -q
```

El comando refine utiliza los pesos iniciales archivados. El archivo corrections.npz guarda en radians los ocho incrementos anteriores a la saturación articular, en el orden 1, 2, 3, 4, 10, 11, 12 y 13 del vector de control. Cada registro corresponde a la acción que precede a la medición del mismo índice en eval.npz.
