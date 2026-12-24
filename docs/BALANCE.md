# Recuperación de MicroDuck con aprendizaje por refuerzo

Esta etapa utiliza la política [alpha_stand de Pollen Robotics](../third_party/policies/NOTICE.md) ya entrenada. Los pesos ONNX se mantienen fijos. El adaptador cambia las observaciones, los límites físicos y la transición entre controladores para ejecutar la red sobre PhysX. La referencia de marcha conserva el ciclo de [la etapa de base libre](FREE.md).

## Ejecutar en Isaac Sim

Desde VS Code abre **Terminal → Ejecutar tarea → PhysX · Caída y recuperación RL**. Pulsa Espacio para iniciar y F para alternar la vista exterior. La otra tarea, **PhysX · Equilibrio RL y navegación**, mantiene la recuperación disponible sin provocar una caída.

Con el [entorno PhysX](PHYSX.md) listo, estos comandos se ejecutan desde la raíz. La primera ejecución instala ONNX Runtime 1.23.2 en el directorio de compilación local para la versión de Python de Kit. El cliente conserva sus dependencias independientes.

```bash
./balance.sh --ready
DUCK_SEED=73 ./balance.sh --push --ready
DUCK_SEED=73 ./balance.sh --push-back --output build/rtx/back
DUCK_SEED=73 ./balance.sh --push --headless --video --output build/rtx/recovery
.venv/bin/python -m native.balance_report build/rtx/recovery.json
.venv/bin/python -m unittest discover -s tests -q
```

Con `--push` o `--push-back`, PhysX aplica un único impulso horizontal de ±0,22 N·s al cuerpo de la cabeza al cumplirse un segundo de simulación. La prueba mantiene la gravedad, los contactos y los motores activos. El controlador desconoce el instante, la intensidad y el signo del impulso. La posición de la base se obtiene de la simulación durante toda la prueba.

## Cómo se levanta

1. [PhysX](../rtx/physical.py) integra a 200 Hz. El controlador recibe datos articulares a 50 Hz y reordena los motores según el nombre de cada articulación. Durante la marcha normal se activa una corrección limitada de la red cuando la inclinación supera unos 7,3°.
2. El [controlador](../rtx/balance.py) reconoce la pérdida de postura por inclinación superior a unos 35° o por altura de base inferior a 8,5 cm. Al caer deja de impulsar la marcha y espera 23 ciclos antes de iniciar la maniobra. El signo de la gravedad proyectada selecciona el filtrado de las órdenes.
3. Las 61 entradas de la política son velocidad angular local, gravedad proyectada, posiciones relativas y velocidades de 14 articulaciones, acción anterior y 13 valores de mando a cero. La salida contiene 14 consignas. Se limitan en el sistema de referencia del robot y se filtran antes de enviarlas a los motores.
4. Para empezar la transición se exigen diez ciclos seguidos con la base por encima de 10,3 cm, inclinación inferior a 10° y velocidad angular menor de 2 rad/s. Se reduce la intervención y se verifica de nuevo la postura antes de caminar. Si se agotan nueve segundos sin recuperación el episodio termina con `recovery_timeout`.
5. Con la cabeza caída, [el cliente](../native/run.py) anula la velocidad y descarta las pistas visuales anteriores. La simulación y el panel siguen activos. Al estabilizarse, el robot vuelve a detectar obstáculos con RGB-D y compara siete trayectorias a dos segundos. Para no detenerse en la línea de paso de un balón, el [planificador](../native/policy.py) evalúa además intersecciones laterales hasta seis segundos usando la velocidad observada.

## Interpretar los datos

El [evaluador](../native/balance_report.py) separa las maniobras de retroceso (`recoveries`) de las reincorporaciones (`upright_returns`). Registra muestras de contacto de cabeza o tronco con el suelo, desplazamiento neto posterior y decisiones con observaciones directas. Las posiciones físicas de los balones sirven para auditoría. El planificador trabaja con la cámara y la pose conocida del robot. Los contactos y las masas son los del modelo simplificado de simulación.

Para reproducir el fallo que motivó la protección de cruce, el primer modelo se detenía cerca de x = 3,43 m y el balón tocó el tronco a los 31,85 s. Una predicción más larga por sí sola tampoco fue suficiente. Algunas vistas parciales del balón se asociaban a un cono. Para esta etapa se redujo la dilatación de las agrupaciones de profundidad, se permite corregir la clase y se conserva la reserva del cruce hasta 5,5 s cuando se pierde la detección. La estimación sigue suponiendo velocidad constante y no contempla todos los rebotes.

## Caída hacia delante, semilla 73

[Vídeo de la maniobra](../evidence/rise.mp4) · [Recorrido completo](../evidence/balance.mp4) · [Fotogramas](../evidence/rise.jpg) · [Registro](../evidence/balance.json) · [Métricas](../evidence/balance-metrics.json) · [Fallo anterior](../evidence/initial-contact-metrics.json)

En la grabación, la inclinación máxima fue 87,25° y se registró contacto de la cabeza con el suelo. La detección ocurrió a los 1,25 s. La maniobra comenzó a los 1,75 s y la estabilización a los 3,00 s. La marcha se reanudó a los 3,65 s. Después, el desplazamiento neto fue 3,03 m y se eligieron rutas con observaciones directas en 542 ciclos. La meta se alcanzó a los 37,95 s simulados sin contactos con obstáculos.

El vídeo se codificó a 20 FPS de simulación. La grabación requirió 88,87 s reales para 760 ciclos, incluidas las pausas de marcha durante la recuperación. Ese perfil histórico solicita 10 Hz con `DUCK_SYNC=1`. El [visor actual](DIRECTIONS.md) usa un intervalo adaptativo. El contador de la ventana indica el rendimiento real. El intervalo de 2,40 s entre detección y marcha está medido en el reloj simulado.

## Caída hacia atrás, semilla 73

[Registro con ventana](../evidence/balance-back.json) · [Informe](../evidence/balance-back-metrics.json)

Una primera prueba con coeficiente de filtrado 0,40 agotó el tiempo de recuperación. Con 0,20 para caída hacia atrás, la inclinación llegó a 133,43°. El sistema detectó la caída a 1,3 s y retomó la marcha a 6,1 s. La base avanzó 3,37 m netos después de reincorporarse y hubo 326 elecciones de ruta con detección directa. Llegó a la meta sin tocar obstáculos. En ventana, 43,0 s de simulación requirieron 58,15 s de reloj (7,41 FPS). No se garantiza tiempo real estricto.

Los dos ensayos publicados usan la misma semilla de balones y dos sentidos de impulso. El frontal se registró a 20 Hz y el trasero a 10 Hz. No prueban robustez ante todas las posturas, superficies ni contactos durante la caída. No se realizó entrenamiento adicional de la red ni se validó sobre hardware.
