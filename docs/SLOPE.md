# Marcha después de una caída en pendiente

## Qué se ha entrenado

Se mantiene congelada la red ONNX de incorporación. La [política de marcha](../models/slope.json) se activa después de levantarse en una pendiente transversal. El controlador conserva la rama que se usó al incorporarse, elegida por la normal de contacto y la velocidad de la base. No recibe la etiqueta del impulso. En suelo plano se descarta este contexto. No hay teletransporte ni fuerzas estabilizadoras sobre la base.

Se registraron 700 episodios de búsqueda de pesos y 32 ensayos de transición. Los archivos `evidence/walk*.json` incluyen variantes descartadas. El [registro de transición](../evidence/slope-timing.json) permite reconstruir la selección final.

El [entrenador](../rtx/slope.py) realiza búsqueda por entropía cruzada en PhysX. Cada generación prueba diez acciones parametrizadas y actualiza la distribución con las tres mejores. Se ajustan amplitud de zancada, inclinación lateral, cadera, tobillo, separación y amortiguación giroscópica. Las variantes experimentales también exploran flexión de rodilla y transferencia lateral sincronizada con la fase de marcha. Cada propuesta se evalúa tras una caída real en simulación. El entrenamiento corta el episodio ante una segunda caída. La evaluación conserva el horizonte completo.

Se mide avance proyectado sobre el rumbo al levantarse, además de la distancia horizontal total. Para detectar arrastre se calcula la distancia del vértice más bajo de cada caja de colisión al plano de apoyo a 50 Hz. Se registra alternancia cuando cambia el pie que supera 2 mm y el otro queda por debajo de 1,5 mm. El registro de contactos exclusivos de PhysX se conserva por separado. Estas señales no descartan todo deslizamiento.

## Resultados en PhysX

Se repitieron cuatro caídas transversales con impulso de 0,36 N·s y una ventana de tres segundos tras la incorporación. La [política anterior](../evidence/long-before.json) no completó ninguno de los cuatro casos. La [evaluación actual](../evidence/slope-audit-long.json) distingue distancia y marcha.

| Pendiente | Impulso | Avance en 3 s | Alternancias de elevación | Cambios de contacto exclusivo | Resultado |
|---|---:|---:|---:|---:|---|
| 10° | 90° | 13,3 cm | 3 | 1 | Marcha lenta, posible arrastre |
| 10° | 270° | 23,7 cm | 12 | 10 | Marcha sostenida |
| 15° | 90° | 9,8 cm | 0 | 0 | Incorporación estable con arrastre |
| 15° | 270° | — | — | — | No se incorporó |

El campo histórico `result` solo exige desplazamiento y estabilidad. Por ello marca como recuperado el caso de 15° y 90° aunque no hubo marcha alterna. Ningún registro demuestra estabilidad indefinida. La política a 15° queda como estabilización experimental.

En el [banco original de 22 pruebas](../evidence/slope-audit.json), con 1,2 s y más de 6 cm netos, el resultado fue 2/8 a 10°, 0/8 a 15° y 6/6 junto a paredes. La [versión anterior](../evidence/terrain-adapted.json) conseguía 3/8, 0/8 y 6/6. A 10° y 90° el nuevo arranque recorrió solo 2,8 cm al corte corto. La política previa pasó ese corte y recayó al ampliar el horizonte. Se eligió priorizar evitar la recaída. Para desactivar únicamente el ajuste de marcha, usa `DUCK_NO_GAIT=1`.

## Reproducción en Isaac Sim

Desde la raíz, tras preparar los entornos indicados en [equilibrio](BALANCE.md).

```bash
for grade in 10 15; do
    for focus in '' fine; do
        DUCK_GRADE="$grade" DUCK_FOCUS="$focus" DUCK_TRAIN=walk DUCK_WALK_TICKS=600 ./balance.sh --train-contact
    done
done
for focus in steps lift shift flex reverse; do
    DUCK_GRADE=15 DUCK_FOCUS="$focus" DUCK_TRAIN=walk DUCK_WALK_TICKS=600 ./balance.sh --train-contact
done
DUCK_TRAIN=timing DUCK_WALK_TICKS=600 ./balance.sh --train-contact
.venv/bin/python -m rtx.slope > build/rtx/candidate.json
DUCK_LONG=1 DUCK_NO_GAIT=1 DUCK_WALK_TICKS=600 DUCK_REPORT=build/rtx/before.json ./balance.sh --stress
DUCK_LONG=1 DUCK_WALK_TICKS=600 DUCK_REPORT=build/rtx/after.json ./balance.sh --stress
DUCK_AUDIT=1 DUCK_REPORT=build/rtx/short.json ./balance.sh --stress
```

La última búsqueda usa la [semilla congelada](../evidence/slope-seed.json) y compara cuántos ciclos de 20 ms conviene mantener la marcha original antes del cambio. El exportador prioriza alternancia y cumplimiento del banco corto entre las políticas que completan tres segundos con avance suficiente. El candidato se guarda aparte. Las pruebas utilizan los pesos versionados de forma predeterminada. El ajuste a 10° y 15° reutiliza casos del banco. Los resultados son mediciones deterministas de esos escenarios y no estiman el rendimiento sobre pendientes desconocidas.

## Presentación RTX

El hilo SDL administra ventana, teclado y presentación. Una cola de hasta tres paneles completos absorbe variaciones de llegada. Al llenarse se descarta el panel más antiguo sin bloquear las órdenes de navegación. El panel y su escena ampliada viajan juntos. El reloj de presentación apunta a 30,3 Hz y evita ráfagas después de una pausa. El coste es una demora visual adicional. El control mantiene su propia frecuencia y no espera al visor.

```bash
DUCK_SECONDS=20 DUCK_SEED=73 DUCK_CHECK_DEPTH=1 ./balance.sh --stream --angle 45 --output build/rtx/paced
.venv/bin/python -m native.stream_report build/rtx/paced.json
```

El [medidor](../native/stream_report.py) cuenta solo imágenes cambiadas con marca temporal después de la presentación SDL. Las decisiones sin presentación no suman FPS. Se mide el intervalo entre presentaciones, el número de intervalos superiores a 50 ms y la demora desde la recepción. No se mide el barrido del monitor. Se conserva la configuración visual RTX anterior.

### Medición con ventana

| Indicador | Perfil anterior | Presentación regulada |
|---|---:|---:|
| FPS presentados | 34,73 | 30,30 |
| Intervalo p95 | 54,23 ms | 34,13 ms |
| Intervalo p99 | 80,50 ms | 34,94 ms |
| Intervalos superiores a 50 ms | 40 | 0 |
| Demora visual mediana desde recepción | 9,13 ms | 76,79 ms |

[Registro anterior](../evidence/rtx-display.json) · [Registro nuevo](../evidence/rtx-paced.json) · [Métricas](../evidence/rtx-paced-metrics.json).

La ejecución nueva duró 20,07 s entre llegadas y alcanzó un factor de tiempo real de 0,998. Se mostraron 610 de 810 paneles. El intervalo máximo fue de 36,10 ms. La cámara y el planificador procesaron 40,31 imágenes nuevas por segundo. El resultado depende de la carga del equipo. Las mediciones se hicieron en momentos distintos y no permiten atribuir toda la diferencia al programador de presentación. En una [prueba preliminar bajo carga](../evidence/rtx-paced-loaded.json), con entrenamientos simultáneos, el visor entregó 25,00 FPS y 70 intervalos superiores a 50 ms. Un intento de arranque simultáneo también falló en Kit antes de mostrar la ventana.
