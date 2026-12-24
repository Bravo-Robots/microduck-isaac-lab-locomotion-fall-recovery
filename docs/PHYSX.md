# MicroDuck · Peatones y recuperación en Isaac Sim

[Recorrido normal](../evidence/physx.mp4) · [Bloqueo temporal](../evidence/physx-blocked.mp4) · [Registro normal](../evidence/physx.json) · [Registro con bloqueo](../evidence/physx-blocked.json)

## Abrir el simulador

En VS Code elige **Terminal → Ejecutar tarea → PhysX · Recuperación ante bloqueo**. Espacio inicia o pausa la ventana. Esc sale. La tarea **PhysX · Cruce con peatones** ejecuta la variante sin pausa programada. La escena se calcula en Isaac Sim 5.1.0.0 con RaytracedLighting y se presenta en una ventana de control independiente de Kit.

Se probó con Linux, una RTX 4090 Laptop, Python 3.11 para Isaac Sim y Python 3.12 con Tk para el cliente. Configura `ISAAC_PYTHON` si tu instalación de Isaac Sim no utiliza `~/env_isaaclab/bin/python`. Desde la raíz del proyecto, ejecuta las pruebas de una en una.

```bash
uv sync --frozen
./physx.sh --people --ready
./physx.sh --blocked --ready
INSPECT_PEOPLE=1 ./physx.sh --people --headless --video --output build/rtx/normal
./physx.sh --blocked --headless --video --output build/rtx/bloqueo
.venv/bin/python -m unittest discover -s tests -q
```

El primer inicio prepara la geometría y los objetivos motores. El registro del servidor queda en `build/rtx/native.log`. Las cuatro vistas de inspección opcionales se guardan en la misma carpeta. El arranque, la compilación de sombreadores y la preparación de la referencia no cuentan como tiempo de recorrido.

## Qué calcula PhysX

[physical.py](../rtx/physical.py) crea 15 cuerpos con sus masas, 14 articulaciones revolutas y motores angulares. El integrador avanza a 50 Hz. Los pies, el tronco y la cabeza tienen volúmenes de colisión simplificados. La altura depende de la gravedad, las articulaciones y el apoyo de los pies. Una junta D6 externa mantiene el tronco erguido y ayuda al avance, retroceso y giro. No se asigna la posición de la base en cada fotograma. El registro incluye posición de los pies, contactos notificados por PhysX y pose óptica.

[prepare.py](../native/prepare.py) usa MuJoCo una sola vez para convertir la postura inicial y extraer un ciclo de 16 muestras articulares de la marcha ONNX. Durante el recorrido PhysX calcula el movimiento. Las inercias están aproximadas y la asistencia externa aporta trabajo. Esta prueba no valida equilibrio bípedo autónomo ni transferencia directa al robot real.

## Personas, objetos y cámara

Los dos adultos de [Microsoft Rocketbox](../THIRD_PARTY.md) utilizan mallas, vestuario, rostros, cabello y zapatillas texturizados. [bake.py](../native/bake.py) aplica las animaciones esqueléticas a las mallas con Blender 4.5. Los resultados se distribuyen en [people](../native/people). [walkers.py](../rtx/walkers.py) interpola las posturas según la distancia recorrida y el desplazamiento de los vértices de las suelas en contacto. El apoyo se ajusta al parqué. Los cruces son programados y los peatones tienen envolventes cinemáticas de colisión. La caja y el balón son obstáculos estáticos. El balón no rueda.

La cámara RGB-D de la cabeza usa 320 × 240 píxeles y distancia focal de 96 píxeles. La vista externa solo sirve para supervisión. [policy.py](../native/policy.py) reconstruye puntos a partir de profundidad axial y pose óptica simulada. Descarta suelo y gradas, agrupa superficies por proximidad y asigna clases por altura y color. Puede dividir una persona en dos detecciones, confundir piernas parcialmente visibles o perder una pista. El sistema conoce los límites de la pista y la meta, sin acceso al guion de los peatones ni a sus posiciones reales para decidir.

## Decisión y recuperación

Cada 200 ms simulados se comparan siete arcos de dos segundos. Se descartan márgenes inferiores a 4,5 cm. El verde indica el arco elegido, azul las alternativas, rojo los vetos y amarillo discontinuo el movimiento previsto de los obstáculos. La prioridad de paso de un peatón puede anular todas las órdenes de avance aunque queden arcos azules.

Tras cuatro decisiones bloqueadas, se busca un punto 11 cm detrás sobre terreno recorrido recientemente. Si la memoria no predice conflicto, se solicita un retroceso de hasta cuatro decisiones y se vuelve a esperar o avanzar. La cámara frontal no verifica puntos ciegos traseros. Una barrera persistente puede dejar al robot en espera. La prueba cubre bloqueos temporales en simulación, sin garantías de seguridad para personas reales.

Se considera éxito entrar en un radio de 17 cm de la meta antes de 36 segundos. El cliente termina si recibe un contacto ajeno al suelo o si la base sale del área de prueba. Cada JSON permite revisar las órdenes, las alternativas y las observaciones que motivaron cada decisión. Los vídeos codifican cinco imágenes por segundo. El tiempo de reloj de cada prueba se registra por separado.

## Comprobaciones visuales y físicas

[Frente](../evidence/athletes/front.png) · [Perfil](../evidence/athletes/profile.png) · [Segundo deportista](../evidence/athletes/runner.png) · [Apoyo de las zapatillas](../evidence/athletes/shoes.png)

Las cuatro capturas anteriores son inspecciones con cámara externa de la misma escena, antes de iniciar la física. Los vídeos incluyen el sensor y las decisiones en cada actualización. Las pruebas utilizan los mismos dos personajes y dos recorridos programados. No miden generalización a otros peatones.

Para reconstruir el [resumen de eventos](../evidence/physx-metrics.json), ejecuta `.venv/bin/python -m native.evaluate` desde el repositorio. Los campos x0 y x1 son posiciones medidas en la primera y última observación de cada estado. Los contactos se cuentan por pares notificados en cada intervalo de control, no por fotograma renderizado. En el caso bloqueado se observa el retroceso entre 2,2 y 3,0 segundos y el avance se reanuda a los 8,4 segundos.

| Prueba | Resultado | Tiempo simulado | Reloj sin arranque | Decisiones | Retrocesos | Contactos ajenos al suelo |
|---|---|---:|---:|---:|---:|---:|
| Cruce | Meta | 27,8 s | 28,44 s | 140 | 2 | 0 |
| Bloqueo | Meta | 29,8 s | 29,09 s | 150 | 1 | 0 |

Las dos grabaciones se realizaron sin ventana con la misma composición que el visor. El rendimiento medido fue de 4,92 y 5,16 actualizaciones por segundo de reloj, respectivamente. El visor limita el ritmo a 5 Hz. No es una garantía de tiempo real estricto.
