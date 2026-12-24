# Recuperación multidireccional y visor RTX

En VS Code ejecuta la tarea **PhysX · Empujón en cualquier dirección**, escribe el ángulo y pulsa Espacio en el visor. El impulso horizontal parte de +X hacia +Y. La dirección del panel indica la inclinación local medida del robot, que puede diferir del empujón.

```bash
DUCK_SEED=73 DUCK_IMPULSE=.36 ./balance.sh --angle 270 --ready
./balance.sh --sweep
DUCK_SEED=73 DUCK_CHECK_DEPTH=1 ./balance.sh --angle 45 --headless --video --output build/rtx/diagvideo
```

## Banco de PhysX

Se aplica un impulso en la cabeza tras un segundo de marcha sobre suelo plano. Cada ensayo parte de la misma fase, sin objetos ni render. La base queda libre durante la maniobra. La política ONNX preentrenada alpha_stand usa la orientación para ajustar la amplitud de las acciones. Si a los siete segundos sigue sin estabilizarse, el controlador puede limpiar el historial de acciones y reintentar hasta dos veces. El último intento tiene un límite de nueve segundos. No se recoloca el cuerpo.

| Impulso | Caídas recuperadas | Resistidos | Mediana | Máximo |
| --- | --- | --- | --- | --- |
| 0,22 N·s | 20 de 20 | 4 | 2,89 s | 12,70 s |
| 0,36 N·s | 24 de 24 | 0 | 3,72 s | 16,68 s |

[48 ensayos](../evidence/directions.json) en pasos de 15°. Cinco exigieron reintentos. Se comprueba la vuelta a la marcha durante 1,2 s adicionales con altura final de base superior a 10 cm y desplazamiento superior a 6 cm. El resultado solo cubre las condiciones ensayadas. Un balón puede golpear al robot durante la maniobra y una pared puede limitar el espacio de giro.

## Gimnasio y rendimiento

El visor reutiliza el búfer de imagen y ajusta el intervalo de planificación entre 50 y 150 ms. PhysX mantiene 200 Hz simulados y el control 50 Hz. Se conserva el render RTX, los materiales, la iluminación y las resoluciones de cámara. Si la muestra de profundidad coincide con la anterior, se solicita otra actualización de Kit para reducir el riesgo de usar una imagen vieja. DUCK_CHECK_DEPTH=1 guarda diagnósticos de reproyección. DUCK_SYNC=1 recupera el paso fijo de 10 Hz.

- [Ventana interactiva](../evidence/viewer-metrics.json) con semilla 73 y empujón de 45°. Se procesaron 391 ciclos en 35,59 s reales para 34,35 s simulados, 10,99 FPS y factor 0,965. Dos recuperaciones completas. La ventana se cerró durante la tercera caída. La referencia anterior de 7,41 FPS usaba otro sentido de impulso y otra duración.
- [Vídeo del circuito](../evidence/diagonal.mp4) con [métricas](../evidence/diagonal-metrics.json). El perfil de grabación fija 20 fotogramas por segundo simulado. Generar 38,5 s llevó 69,82 s. Caída a los 1,25 s y marcha a los 3,75 s. Después hubo 558 decisiones visuales y 3,02 m de desplazamiento hasta alcanzar la meta sin contactos registrados con obstáculos.

El ritmo interactivo depende de la carga. Una misma semilla reproduce la configuración inicial de los balones, pero el instante de cada decisión puede cambiar la ruta.
