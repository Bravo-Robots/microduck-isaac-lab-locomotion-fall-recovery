# MicroDuck en pendiente transversal de 15°

**Resultado experimental.** La incorporación seguida de marcha sigue sin resolverse. La rampa gira sobre X. El avance se mide sobre X, cruzando la pendiente. No se ha certificado subida frontal ni ausencia absoluta de arrastre.

[Vídeo de dos ensayos](../evidence/curriculum/replay.mp4) · [Informe por episodio](../evidence/curriculum/eval.json) · [Trazas](../evidence/curriculum/eval.npz) · [Pesos seleccionados](../models/curriculum/)

## Qué aprendió cada etapa

Cada fila resume 256 simulaciones de cuatro segundos con perturbaciones iniciales pequeñas. Son comprobaciones de selección y no estimaciones de generalización. Las etapas se entrenaron por separado incluso cuando fallaba la anterior.

| Etapa | Criterio | Cumplen |
|---|---|---:|
| Incorporación lateral | Tres segundos seguidos erguido | 12 |
| Transferencia desde pie | Estabilidad, alternancia y deslizamiento limitado | 71 |
| Marcha corta desde pie | Lo anterior más avance y sin recaída | 137 |
| Variante de zancada amplia | Mismo criterio de marcha | 69 |

Isaac Lab ejecuta PhysX a 200 Hz, control a 50 Hz y sensores en B6 y B15. La base queda libre después del reinicio. El controlador conoce la normal de la rampa simulada. La política ONNX de incorporación se mantiene congelada. El método de entropía cruzada ajusta la respuesta al giro y la postura de captura. Después optimiza el balanceo y flexión con recompensa por descargar ambos pies. La marcha hereda ese patrón e incorpora oscilación sagital. El contacto determina la captura y la recompensa. La fase del paso es periódica.

Se ensayó PPO con una acción gaussiana por episodio para ajustar la captura y la transición. No consiguió secuencias completas desde el suelo y se descartó. La variante evaluada espera 0,40 s e interpola durante 0,28 s. Selecciona la marcha por orientación al apoyar y usa un ajuste específico para giros hacia −X en la rampa negativa. Se hicieron siete generaciones para ese ajuste. Otras cinco con mayor premio al avance tampoco dieron secuencias válidas durante la búsqueda y se descartaron. El visor conserva su política previa.

## Evaluación independiente

Semilla 237, siete segundos, ambos signos de pendiente, perturbación angular uniforme de ±0,12 rad. Se ensayan los dos costados desde una inclinación inicial de ±1,52 rad respecto a la rampa y arranques de pie.

| Inicio | Estables durante 3 s | Superan todo |
|---|---:|---:|
| Lateral | 8/256 | 0/256 |
| De pie | 53/128 | 3/128 |

Los ocho casos laterales estables corresponden al mismo costado en −15°. El ensayo 17 mantuvo 6,26 s de estabilidad con cuatro alternancias y 2,83 cm/s de deslizamiento medio, pero avanzó solo 1,48 cm en la ventana medida. La transferencia al primer paso sigue siendo el principal problema. La próxima comparación debería entrenar con estados reales de aterrizaje y variar la fase según la descarga medida en cada pie.

El evaluador exige altura superior a 9,5 cm, coseno vertical mayor que 0,90, controlador activo y permanencia dentro del área. En la primera ventana estable de tres segundos se exigen más de 6 cm de avance, tres cambios de pie y velocidad tangencial media bajo carga inferior a 3 cm/s. El pie libre debe superar 2 mm durante dos muestras seguidas con el contrario cargado por encima de 0,15 N. Se rechazan recaídas hasta el final. El despeje se estima con una caja de la suela. Una media baja puede ocultar deslizamientos breves.

El vídeo reproduce los 15 cuerpos registrados en PhysX con las mallas de MuJoCo a 25 fps. La pista es ilustrativa. No es una captura RTX en vivo. Se seleccionaron por éxito, alternancias y duración estable los ensayos 197 y 252. El segundo avanzó 6,79 cm, alternó 11 veces y registró 1,88 cm/s de deslizamiento medio. Ambos son ejemplos destacados y no representan la frecuencia de éxito.

## Reproducción desde la raíz

Con el entorno de [Isaac Lab](LAB.md), ejecutar la tarea de VS Code «Isaac Lab · Evaluar currículo a 15°» o el primer comando. Se crea una carpeta nueva en build. Los demás comandos recalculan los resultados archivados y regeneran el vídeo. La ejecución GPU puede variar.

```bash
./curriculum.sh
.venv/bin/python -m lab.stages
.venv/bin/python -m lab.report evidence/curriculum/eval.npz
MUJOCO_GL=egl DUCK_FREE=1 DUCK_BALANCE=1 .venv/bin/python -m lab.replay
```

Para entrenar una nueva variante con zancada corta en un directorio independiente, ejecutar lo siguiente. El último paso prueba la transición PPO experimental. Para comparar con los parámetros seleccionados usar la tarea de evaluación anterior.

```bash
out=$(mktemp -d build/new-curriculum-XXXXXXXX)
for stage in rise shift walk join; do
  ./lab.sh --curriculum --stage "$stage" --short-stride --envs 256 --updates 8 --output "$out" || break
done
```

Los archivos de evidencia short y walk corresponden respectivamente a zancada corta y amplia. En models/curriculum, walk identifica la corta seleccionada. Los índices de vídeo se guardan en examples.npz. Las columnas de trace contienen posición XYZ, altura normal, coseno vertical, dos fuerzas, dos despejes, dos velocidades tangenciales bajo carga y bandera de control. Las unidades son SI.
