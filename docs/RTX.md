# MicroDuck · Cruces dinámicos con Isaac Sim RTX

[Vídeo de la ventana](../evidence/rtx.mp4) · [Decisiones](../evidence/rtx.json) · [Resultados emparejados](../evidence/rtx-benchmark.json)

## Ejecutar

Configuración probada en Linux con RTX 4090 Laptop, controlador 580.196.07 e Isaac Sim 5.1.0.0 instalado en un entorno independiente de Python 3.11. El entorno del proyecto usa Python 3.12 y requiere Tk para la ventana. Instala las dependencias del repositorio con `uv sync --frozen`. El lanzador presupone que Isaac Sim ya está instalado y configurado en `~/env_isaaclab/bin/python`. Indica otro intérprete mediante `ISAAC_PYTHON` si procede.

En VS Code, abre **Terminal → Ejecutar tarea → Isaac RTX · Cámara y obstáculos móviles**. Espacio inicia o pausa. Esc termina. La primera compilación de sombreadores puede tardar. El registro queda en `build/rtx/kit.log`. Ejecuta una sola instancia por carpeta de trabajo, ya que las exportaciones usan rutas compartidas.

```bash
./rtx.sh --ready
./rtx.sh --mirror -1
./rtx.sh --second 14 --headless --video --output build/rtx/tardio
./rtx.sh --benchmark
.venv/bin/python -m rtx.package
```

El último comando empaqueta la vista estática de arranque con su textura en `build/rtx/MicroDuck-RTX.zip`. Extrae ambos archivos juntos y abre `gym.usda` en la cámara Observer. El recorrido dinámico se ejecuta mediante el lanzador. No hay animación horneada en el USD.

## Cómo leer la ventana

La vista exterior se actualiza con cada decisión. Verde muestra la ruta elegida, azul las alternativas y rojo los vetos. El trazo amarillo discontinuo representa el desplazamiento estimado de cada poste durante dos segundos. El recuadro derecho muestra la imagen de la cabeza y la rapidez estimada en m/s. La tabla indica giro en rad/s, margen mínimo previsto y coste. Los trazos se superponen a la imagen ya renderizada y siguen visibles aunque un objeto oculte el suelo. La etiqueta de espera indica una orden de velocidad cero.

## Separación de responsabilidades

- [prepare.py](../rtx/prepare.py) exporta 70 mallas, colores, materiales base y la arquitectura. [kit.py](../rtx/kit.py) crea la escena métrica, los asientos, las barandillas, las canastas con red, el suelo de arce y las luces. Isaac Sim genera dos vistas mediante RTX RaytracedLighting y Replicator. El sensor de cabeza de 320 × 240 tiene 90° horizontales. La vista externa de 960 × 540 solo alimenta la interfaz.
- [run.py](../rtx/run.py) conserva la marcha articulada ONNX y BAM en MuJoCo con física a 200 Hz y control a 50 Hz. Los postes cinemáticos se actualizan a 50 Hz. El mismo estado se envía por un socket Unix privado a Kit. Se realizan dos actualizaciones de render por captura para compensar el retraso de lectura observado en esta versión. Los contactos se cuentan en cada subpaso. El episodio termina al primer contacto.
- [motion.py](../rtx/motion.py) recibe color, profundidad axial y pose óptica. Aísla superficies naranjas y ajusta cilindros de radio conocido. Asocia centros por proximidad, estima velocidad por regresión temporal y extrapola hasta cuatro segundos si hay oclusión. Los identificadores pueden cambiar al perder una pista. El navegador desconoce el calendario de cruces y las coordenadas reales de los postes. El campo `truth` del registro sirve para evaluar después del recorrido.
- El planificador compara siete respuestas de marcha calibradas, con veinte muestras por trayectoria. En cada instante resta al espacio disponible los radios, el margen por incertidumbre y la antigüedad de la observación. Veta márgenes inferiores a 4,5 cm y favorece pasar por detrás del objeto. Si no queda ninguna opción solicita detenerse. La meta exige quedar a menos de 18 cm del objetivo. El episodio se limita a 30 segundos.

## Qué demuestra la prueba

La cámara entrega profundidad sintética y se conoce la pose exacta, la meta, el ancho de pista, el color y el radio de los postes. La simulación no acredita percepción monocular, personas, obstáculos arbitrarios, frenado seguro, hardware ni marcha nativa PhysX. La arquitectura periférica es visual. El suelo y los postes intervienen en la física. Los reflejos y la iluminación son de RTX con una textura procedural que incluye sombreado de ventanas. La escena no es una captura fotográfica.

En la ejecución grabada, la ventana y la planificación compartieron 94 actualizaciones en 18,74 s simulados y 19,64 s de reloj con grabación. El tiempo de reloj excluye el arranque de Kit. El vídeo se codifica a 5 FPS. Las pruebas sin interfaz no limitan su velocidad al reloj real.

La evaluación cruza dos sentidos y dos instantes de paso del segundo poste por el centro. El primero cruza a los 5,8 s. Las velocidades laterales son 0,16 y 0,17 m/s. Son escenarios de desarrollo, sin significación estadística. La distancia mínima se mide entre el centro de la base y el eje del poste, no entre las superficies. El percentil 95 de error se calcula solo para detecciones visibles frente al centro real más próximo. No cuantifica omisiones. Los registros completos de cada prueba quedan en `build/rtx/trial-*.json`.

| Segundo cruce | Sentido | Resultado | Tiempo simulado | Distancia mínima entre centros | Contactos |
|---|---|---|---|---|---|
| 11.7 s | Ida | Meta | 18.74 s | 39.1 cm | 0 |
| 11.7 s | Espejo | Meta | 20.28 s | 44.0 cm | 0 |
| 14.0 s | Ida | Tiempo agotado | 29.98 s | 33.6 cm | 0 |
| 14.0 s | Espejo | Meta | 20.84 s | 41.7 cm | 0 |

En el cruce tardío de ida, el robot llegó a y = 1,28 m y las siete rutas de avance quedaron vetadas. Permaneció en espera hasta agotar el tiempo. Falta una maniobra de recuperación desde el límite lateral.
