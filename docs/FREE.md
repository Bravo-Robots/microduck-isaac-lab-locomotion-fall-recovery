# MicroDuck con base libre en Isaac Sim 5.1

[Vídeo con planificación](../evidence/free.mp4) · [Cruce](../evidence/free-cross.jpg) · [Datos](../evidence/free.json) · [Informe](../evidence/free-metrics.json)

En VS Code elige **PhysX · Marcha libre y balones aleatorios**. Espacio inicia o pausa, F cambia de cámara y Esc cierra. El contador de FPS reales usa las últimas 16 llegadas al visor. El valor en Hz junto al plan corresponde al tiempo simulado. En verde se muestra la opción elegida, en azul las alternativas y en rojo las vetadas. Al ceder el paso puede no haber ruta verde.

## Reproducción

Usa el entorno [PhysX](PHYSX.md) desde la raíz del proyecto. El lanzador genera una semilla nueva salvo que se indique una. Para reproducir también las decisiones hay que mantener la frecuencia de captura. La física puede variar entre equipos.

```bash
./free.sh --ready
DUCK_SEED=73 ./free.sh --headless --output build/rtx/live73
DUCK_SEED=42 ./free.sh --headless --video --output build/rtx/demo
.venv/bin/python -m native.free_report build/rtx/demo.json
```

## Control y sensado

- [PhysX](../rtx/physical.py) integra cada 5 ms con la base flotante. En este modo no se crea la unión de apoyo. El servidor comprueba su ausencia al iniciar. Gravedad, contactos y los pares de 14 motores determinan el movimiento. Los colisionadores simplifican la carcasa y los pies.
- La [marcha](../rtx/stride.py) reproduce una referencia articular obtenida antes de la ejecución con la política de MuJoCo. Modula las caderas para girar y suaviza el arranque en 200 ms. Es una marcha cíclica de velocidad fija con cambio de sentido, sin política aprendida de equilibrio en línea ni capacidad de levantarse tras caer. Un retroceso ordenado puede deslizar o desplazar poco el cuerpo.
- Cada [balón](../rtx/course_objects.py) tiene 0,62 kg y 12 cm de radio. El [muestreo](../rtx/launches.py) varía la salida dentro de tres carriles, la demora, la deriva y la rapidez. Se fija una sola vez la velocidad lineal y angular al lanzar. PhysX resuelve el resto. Los valores de fricción, amortiguación y restitución son parámetros de simulación sin calibración experimental.
- El [planificador](../native/policy.py) observa RGB-D con pose conocida y evalúa siete arcos de dos segundos. El registro de posiciones físicas de los balones solo sirve para evaluación. La segmentación usa color y geometría. Una oclusión puede dividir una pista visual en varias. El control visual se actualiza a 10 Hz simulados en directo o 20 Hz al grabar, con motores a 50 Hz en ambos casos.
- El perfil de vídeo guarda el panel de 1280 × 720 con una imagen por decisión y sin interpolación. Añadir `--cinema` genera además la vista exterior a 1080p. El circuito anterior, con asistencia, sigue disponible en `./physx.sh`.

## Resultados

| Ejecución | Simulación | Reloj | Planes | Cambios de opción | Contactos fuera del suelo | Inclinación máxima |
|---|---:|---:|---:|---:|---:|---:|
| [Vídeo, semilla 42](../evidence/free-metrics.json) | 39,15 s | 76,28 s | 784 | 59 | 0 | 10,74° |
| [Sin ventana, semilla 73](../evidence/free73-metrics.json) | 39,40 s | 40,54 s | 395 | 68 | 0 | 11,13° |

Ambas alcanzaron el umbral de 17 cm de la meta. Los cambios incluyen transiciones de marcha a espera. El ángulo máximo se calcula sobre las poses muestreadas. Los cruces del eje central se midieron en 4,75, 15,10 y 28,50 s para la primera prueba y en 4,30, 14,10 y 30,80 s para la segunda. Los tiempos de reloj incluyen estabilizar el primer fotograma y excluyen el arranque de Kit. Dos semillas no establecen una tasa general de éxito.

[Registro de la segunda prueba](../evidence/free73.json) · [Evaluador](../native/free_report.py) · [Pruebas](../tests/test_free.py)

[Resumen de los cruces](../evidence/free-highlights.mp4). Se concatenan los intervalos 2–6,45 s, 13,8–17,4 s y 28–31,5 s de la grabación. El reloj superior conserva las marcas de tiempo originales.

A la altura de la caja (x ≈ 1,87 m), la base pasó por y = −0,23 m con la semilla 42 y por y = +0,73 m con la 73. También cambió la frecuencia del sensor entre las pruebas, así que la diferencia no se puede atribuir exclusivamente al azar de los lanzamientos.

## Rendimiento del visor

[Comparación con la semilla 73](../evidence/free-performance.json). La ventana inicial procesó 7,95 FPS. Al enviar la acción recién calculada a Kit antes de componer el panel se alcanzaron 9,72 FPS, con 39,4 segundos simulados en 40,65 segundos reales. Las 395 opciones elegidas y las posiciones XY registradas coincidieron con la prueba sin ventana. Solo se permite una solicitud en curso. El tiempo de una pausa manual también se incluirá en el informe si se ejecuta con pausa.
