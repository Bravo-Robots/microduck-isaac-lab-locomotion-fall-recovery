# MicroDuck · Circuito de baloncesto a escala real

[Vídeo 1080p](../evidence/training-hd.mp4) · [Panel RGB-D](../evidence/training.mp4) · [Datos](../evidence/training.json) · [Métricas](../evidence/training-metrics.json)

## Circuito de entrenamiento

Los [tres pases](../rtx/course_objects.py) cruzan el eje central en x = 1,04, 2,34 y 3,60 m a los 4,9, 16,3 y 26,8 s simulados. Sus velocidades laterales son +0,26, −0,34 y +0,39 m/s. Son cuerpos cinemáticos con colisión y giro programados. El planificador desconoce esos tiempos y posiciones. Estima el movimiento desde la cámara con profundidad y pose conocidas.

Los [13 conos](../rtx/training.py), la caja y la rampa tienen colisión. Los carros con 14 balones, la escalera de agilidad, las cinco vallas y las nueve colchonetas son decorado fuera del paso. El amarillo del panel identifica detecciones con velocidad estimada superior a 0,10 m/s. El verde marca la ruta elegida y el rojo las descartadas por margen.

Para repetir la medición, usa el comando de grabación con `--output evidence/training` y ejecuta `python -m native.training_report`. Se cuentan cambios del índice elegido, incluidas las paradas. Cada identificador de balón requiere observación directa y velocidad lateral estimada superior a 0,10 m/s. Los intervalos entre primera y última observación pueden incluir oclusiones. Un identificador puede fragmentarse.

En la grabación doble, MicroDuck alcanzó la meta en 35,6 s simulados (49,76 s de reloj). Hubo 179 decisiones, 33 cambios de opción y cinco maniobras de recuperación. PhysX solo registró contacto con el suelo. La tasa efectiva fue de 3,60 actualizaciones por segundo real. Esta prueba usa marcha asistida y una única distribución.

## Abrir en VS Code

Con el entorno de [PhysX](PHYSX.md) instalado, elige **Terminal → Ejecutar tarea → PhysX · Circuito de entrenamiento**. Espacio inicia o pausa. **F** alterna entre el panel y la cámara exterior con las trayectorias. Esc cierra. El indicador de 5 Hz expresa el ritmo de decisión en tiempo simulado. El rendimiento real depende de la GPU, la carga y la grabación.

```bash
./physx.sh --ready
DUCK_HD=1 ./physx.sh --ready
./physx.sh --headless --video --cinema --output build/rtx/recording
./physx.sh --people --ready
./physx.sh --blocked --ready
```

La primera opción renderiza la vista exterior a 1440 × 810. La segunda fuerza 1920 × 1080. La tercera produce dos vídeos sincronizados, la vista exterior Full HD y el panel de 1280 × 720, además del JSON de decisiones. Las dos últimas conservan los escenarios de peatones en el nuevo pabellón. Las evidencias de la etapa anterior se conservan como referencia histórica.

## Escala y materiales

La [cancha](../rtx/hall.py) mide 28 × 15 m, con dos metros de margen por lado y techo a 9,5 m. Los aros tienen el borde superior a 3,05 m. Estas cotas siguen las referencias de [pista FIBA](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf#page=6) y [equipamiento FIBA](https://refereeing.fiba.basketball/images/docs/doc/5ebfbbb5a9f17da0f62ab2174cebaa85/FIBABasketballEquipment2018.pdf#page=10). El diseño es una aproximación visual y no una certificación reglamentaria. La ruta de 3,65 m cruza la zona central. Las gradas y canastas son decorativas.

El [generador de suelo](../native/maple.py) combina muestras de arce de Poly Haven en un atlas de 4096 × 4096. Las tablas tienen 8 cm de ancho. Las líneas se dibujan en geometría independiente. La iluminación incluye luz solar, ambiente y tres bancos de luz. La cámara de cabeza se renderiza a 640 × 480. El detector procesa 320 × 240, con reducción por área para el color y muestreo puntual para la profundidad.

Se ha seleccionado [DLSS Quality](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html) y se estabiliza la primera exposición con 24 actualizaciones extra de Kit en la pose real sin avanzar la física. Es una adaptación del principio de [acumulación de subfotogramas de NVIDIA](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html). Las rutas se proyectan antes de reducir la imagen para el panel. El modo F evita esa reducción intermedia.

## Referencia anterior con un solo balón

[Vídeo 1080p](../evidence/court-hd.mp4) · [Panel con detecciones](../evidence/court.mp4) · [Cámara de la cabeza](../evidence/court/objects-eye-0.png) · [Primer fotograma estabilizado](../evidence/court/objects-0.png) · [Datos](../evidence/court.json)

El [balón](../rtx/course_objects.py) tiene 24 cm de diámetro y sigue una trayectoria cinemática transversal a 0,26 m/s con rotación proporcional a la distancia. La caja y la rampa son estáticas. La rampa mide 56 × 40 cm y sube 15,5 cm. La prueba consiste en rodearla, no en subirla. El detector usa color, altura y profundidad simulada con pose conocida. La caja y la rampa conservan una estimación mediana. La velocidad del balón se estima a partir de sus observaciones. Una vista parcial puede producir detecciones duplicadas. La marcha mantiene la asistencia de tronco descrita en la etapa 7.

La grabación doble completó 158 decisiones en 31,4 s simulados y 41,89 s de reloj, con dos retrocesos y sin contactos registrados fuera del suelo. Las dos salidas se codifican a 5 FPS de simulación. Esta prueba de desarrollo solo cubre una distribución del circuito.

En [la prueba con ventana](../evidence/court/metrics.json) y sin grabación, las 158 decisiones se calcularon en 36,86 segundos de reloj, con 4,29 actualizaciones por segundo de media. El tiempo incluye estabilizar el primer fotograma y excluye arrancar Kit. El visor no garantiza 5 Hz de reloj en este equipo.
