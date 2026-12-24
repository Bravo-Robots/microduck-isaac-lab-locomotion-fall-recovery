# MicroDuck en Isaac Lab · PPO y contacto plantar

## Resultados

| Perfil en la rampa de 15° | Estabilidad de 3 s tras empezar de lado | Estabilidad de 3 s al empezar de pie | Marcha completa |
|---|---:|---:|---:|
| [Inicial sin PPO](../evidence/ppo/original-base.json) | 0/64 | 0/32 | 0/96 |
| [Inicial con PPO](../evidence/ppo/original.json) | 0/64 | 0/32 | 0/96 |
| [Zancada corta sin PPO](../evidence/ppo/transfer-base.json) | 0/64 | 5/32 | 0/96 |
| [Zancada corta con PPO](../evidence/ppo/transfer.json) | 0/64 | 14/32 | 0/96 |

La política de zancada corta entrenada aumenta la duración media del mejor tramo erguido al empezar de pie de 1,49 a 2,50 s. En los arranques de lado baja de 0,033 a 0,020 s. En los 14 casos estables avanzó entre 0,4 y 3,8 cm sin alternancia válida. La optimización favoreció conservar el apoyo frente a caminar. La [variante de control por carga con el actor intermedio](../evidence/ppo/plant-72.json) tampoco superó el criterio. No se ha sustituido el controlador del gimnasio.

La [prueba de transición por contacto](../evidence/ppo/handoff.json) reserva PPO para después de la incorporación. El tramo erguido medio de los arranques laterales subió a 0,062 s, sin alcanzar los tres segundos. Se reproduce con el actor transfer y la opción `--profile handoff`.

![Estabilidad lateral y evolución de las dos optimizaciones](../evidence/ppo/comparison.png)

## Alcance

El laboratorio reutiliza los 14 motores, los límites y los colisionadores del modelo PhysX de este proyecto. La base queda libre. Cada entorno tiene su propia rampa de 5 × 5 m. No hay ayudas mecánicas ni reposicionamiento durante el episodio. Las pruebas se ejecutan sin renderizado. Estos pesos son experimentales y el visor RTX conserva la política de navegación anterior.

Dos instancias de ContactSensor de Isaac Lab miden la fuerza de reacción de los cuerpos B6 y B15. Se proyecta la fuerza sobre la normal del suelo para estimar la carga plantar. Son fuerzas agregadas por pie. No se simula una matriz de presión. La separación se calcula desde la esquina más baja de cada suela y la velocidad tangencial incorpora la rotación del pie. Ambas son estimaciones geométricas. Se usa la normal conocida del plano de simulación, además del estado de la base y las articulaciones. La transferencia al robot físico exigiría estimar esas señales.

## Entrenamiento

El [lanzador](../lab/train.py) crea 256 articulaciones en PhysX GPU con pasos de 5 ms. Cada agente actúa a 50 Hz. La semilla 83 genera una pendiente de 8° a 17° por entorno y fija una cuarta parte en 15°. La inclinación cambia de signo entre entornos y permanece fija durante cada ejecución. El arranque se sortea entre postura erguida y dos posiciones laterales. El episodio dura 300 decisiones, seis segundos. La simulación se reinicia entre episodios.

La [prueba de equivalencia](../lab/check_teacher.py) con 32 entradas dio una desviación absoluta máxima de 0,0000191 en CPU. La red de incorporación alpha_stand se lee desde ONNX y ejecuta sus capas congeladas en PyTorch. El [actor PPO](../lab/learn.py) aprende 14 correcciones sobre esa referencia y el ciclo de marcha. Recibe 62 valores, entre ellos las fuerzas de ambos pies, la altura de las suelas, la fase y la última corrección filtrada. La política gaussiana tiene desviación 0,32. Se emplean GAE con descuento 0,99 y lambda 0,95, recorte 0,2, Adam a 0,0005, cuatro épocas y cuatro minilotes por época. Cada actualización usa 12.800 transiciones.

- El perfil original completa 120 actualizaciones y 1.536.000 transiciones.
- El perfil transfer acorta la zancada, modifica la gravedad de referencia y recompensa el intercambio de apoyos. Penaliza la velocidad tangencial bajo carga. Completa 144 actualizaciones y 1.843.200 transiciones.

Las recompensas de perfiles distintos no son comparables. El campo walking del registro de entrenamiento indica el modo de control al final del lote. No certifica una marcha correcta. Los archivos PT guardan el actor, sin el crítico ni el estado de Adam. La opción de reanudar sirve para iniciar otro ajuste desde el actor.

## Validación física

Cada evaluación usa 96 entornos durante siete segundos a 15° con semilla 109, ambos signos y una perturbación de hasta ±0,12 rad en la inclinación inicial. Hay 32 arranques de pie y 64 laterales. El robot parte tumbado de lado en esos 64 casos y se deja asentar bajo gravedad. No son impactos mientras camina. La semilla se ha usado para comparar variantes, por lo que corresponde a validación y no a una prueba independiente de generalización.

El [evaluador](../lab/report.py) exige que la base permanezca a más de 9,5 cm del plano, con coseno vertical mayor que 0,90, dentro de la pista y con el controlador de marcha activo durante 151 muestras consecutivas. Para aprobar exige además avance de más de 6 cm en el eje longitudinal de la pista, tres alternancias, velocidad media bajo carga inferior a 3 cm/s y ausencia de recaída hasta el final. Solo cuenta un pie elevado si supera 2 mm, está descargado y el opuesto soporta más de 0,15 N durante dos muestras consecutivas. Esta tolerancia no garantiza deslizamiento cero.

## Reproducción

Se ha usado Isaac Lab 2.3 con Isaac Sim 5.1, PyTorch con CUDA y ONNX en el entorno de Isaac Lab. Define ISAAC_PYTHON si tu intérprete está en otra ubicación. Desde la raíz del proyecto ejecuta lo siguiente.

```bash
uv sync --frozen
PYTHONPATH=rtx ~/env_isaaclab/bin/python lab/check_teacher.py
./lab.sh --envs 256 --updates 120 --output build/ppo
./lab.sh --profile transfer --envs 256 --updates 144 --output build/lab-transfer
for profile in original transfer; do
    ./lab.sh --evaluate --profile "$profile" --seed 109 --envs 96 --output "build/$profile-base"
    ./lab.sh --evaluate --profile "$profile" --seed 109 --envs 96 --resume "models/ppo/$profile.pt" --output "build/$profile-eval"
done
.venv/bin/python lab/report.py build/transfer-eval/eval.npz
~/env_isaaclab/bin/python lab/plot.py
```

Cada NPZ contiene la pendiente, el tipo de arranque y una traza de 350 muestras por entorno. Los canales son posición XYZ, altura libre, coseno vertical, dos fuerzas normales en N, dos separaciones en m, dos velocidades tangenciales bajo carga en m/s y modo de marcha. La ejecución en GPU puede variar ligeramente entre repeticiones.
