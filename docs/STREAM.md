# RTX en vivo y recuperación con contactos

> Las cifras de esta página corresponden al perfil anterior. Consulta las [mediciones actuales con ventana y el ajuste por terreno](CONTACT.md).

Desde la raíz del proyecto, con los entornos de Isaac Sim y Python preparados como en el [perfil de equilibrio](BALANCE.md), ejecuta una de estas opciones.

```bash
DUCK_SEED=73 ./balance.sh --stream --angle 45 --ready
DUCK_REPORT=build/rtx/stress.json ./balance.sh --stress
```

Espacio inicia la marcha. El modo interactivo separado usa dos instancias locales de Kit y el cliente de navegación. Requiere más memoria de GPU. Para repetir una grabación con paso fijo, usa el modo anterior sin `--stream`.

## Cómo se separan los relojes

1. [PhysX](../rtx/dynamics.py) integra la articulación libre y los balones a pasos de 5 ms. Cada cuatro pasos actualiza la marcha y la política ONNX cuando corresponde. Esta instancia utiliza una escena en memoria independiente.
2. [El canal local](../rtx/stream.py) entrega una instantánea con 15 cuerpos, tres balones y contactos acumulados. Mientras se dibuja, PhysX sigue avanzando con la última orden. Si deja de recibir peticiones durante unos 250 ms, congela el avance hasta que el cliente vuelva. La pausa inicial espera sin avanzar.
3. [RTX](../rtx/physical.py) copia las transformaciones y calcula la cámara desde la cabeza. Conserva iluminación, DLSS, mallas, sombras, RGB-D de 640 × 480 y perspectiva exterior de 960 × 540. El cliente recibe RGB-D a 320 × 240, como en la versión anterior.
4. [Navegación](../native/run.py) usa las observaciones RGB-D para escoger trayectorias y envía velocidades. La estimación visual sigue dependiendo de imágenes nuevas. Las posiciones de balones de la simulación se registran para evaluación. En este modo los impactos con balones y el contacto con la rampa permiten continuar y quedan registrados.

## Ensayos físicos

[Datos de 19 episodios](../evidence/stress.json). Escenas aisladas sin RTX. Cada una usa una base libre y la política preentrenada. Se mide la altura perpendicular al plano de contacto de PhysX, ignorando caras verticales. Esta estimación necesita sensores equivalentes para transferirse a un robot real.

| Condición | Recuperación sostenida | Sin caída | Fallo |
| --- | ---: | ---: | ---: |
| Pendiente transversal | 4 | 0 | 4 |
| Pared lateral | 3 | 2 | 1 |
| Dos balones | 4 | 1 | 0 |

- En un plano inclinado con los pies inicialmente alineados se aplican impulsos laterales de 0,36 N·s. A 3° y 6° se recuperó en ambos sentidos. A 10° se levantó y recayó. A 15,47° perdió el equilibrio antes del impulso. Se marca fallo si sale de la franja de ±2 m. La prueba mide apoyo en pendiente, sin transición desde el suelo a la cuña del gimnasio.
- Se registró contacto con la pared en los seis episodios. A 14 cm evitó la caída, a 21 cm recayó en un sentido y a 28 cm se recuperó en ambos.
- Dos esferas físicas de 620 g y 12 cm de radio rodaron desde lados opuestos a 1, 1,3, 1,6, 2 y 2,4 m/s. Se verifican los dos contactos en cada episodio. A 1,6 m/s hubo dos caídas y dos reincorporaciones. A 2,4 m/s resistió ambos impactos. No se aplica ningún impulso adicional al robot.

El criterio exige igual número de caídas y reincorporaciones, 1,2 s de marcha tras la última, altura final superior a 10 cm y desplazamiento neto superior a 6 cm. El desplazamiento puede incluir deslizamiento. Cada configuración se ensayó una vez. Estos resultados no estiman probabilidades de éxito.

## Medición RTX

```bash
DUCK_SECONDS=20 DUCK_SEED=73 DUCK_CHECK_DEPTH=1 ./balance.sh --stream --angle 45 --headless --output build/rtx/stream-live
.venv/bin/python -m native.stream_report build/rtx/stream-live.json
DUCK_SECONDS=12 DUCK_SEED=73 DUCK_CHECK_DEPTH=1 ./balance.sh --stream --angle 45 --headless --video --output build/rtx/stream
```

El [vídeo](../evidence/stream.mp4) contiene 276 fotogramas a intervalos variables, con un fotograma por observación. En el gimnasio se detectó una caída a 1,24 s y se reanudó la marcha a 3,78 s. El reloj del vídeo usa el tiempo de PhysX. Es un fragmento con un empujón diagonal, separado del banco de contactos.

El [informe de grabación](../evidence/stream-metrics.json) registra 22,83 imágenes nuevas por segundo entre la primera y la última entrega, con cero duplicados consecutivos. La tasa total incluye el calentamiento de la cámara. El indicador de frescura compara CRC32 del RGB exterior antes de dibujar el panel. El error de suelo estima la sincronización de la profundidad en marcha, con una mediana de 0,62 mm. No mide la precisión absoluta de un sensor físico.

Las pruebas usan una RTX 4090 Laptop compartida con otro entrenamiento. Se renderizan ambas cámaras y el panel sin la presentación final de Tk. La sesión con ventana terminó tras cuatro imágenes, insuficientes para medirla. Los 30 FPS sostenidos son un objetivo pendiente. El modo de grabación a intervalos variables se selecciona con `--stream --video`. Para cine a paso fijo usa `--cinema` sin `--stream`.

En la [prueba final sin grabación](../evidence/stream-live-metrics.json), el trabajador respondió a las peticiones de imagen durante la espera entre dos ciclos de control. Hubo 469 imágenes en total y 468 cambios en 20,04 s entre entregas, equivalentes a 23,35 FPS nuevos. El percentil 95 del intervalo fue de 55,28 ms y el factor de tiempo real fue de 0,998. Se registraron una caída, una reincorporación y 118 inferencias ONNX. La ejecución terminó por duración programada. El campo `recoveries` cuenta maniobras de desbloqueo del navegador y `rises` cuenta reincorporaciones físicas.
