# Recuperación por contacto y presentación RTX

## Qué cambia en el robot

El controlador conserva la red preentrenada `alpha_stand` en ONNX. Un ajuste por refuerzo sin gradientes aprende correcciones de dimensión reducida mediante el método de entropía cruzada. Cada candidato actúa en un episodio de PhysX. La recompensa favorece mantenerse erguido y recuperar la marcha. Las mejores muestras guían la distribución de la siguiente generación. Los pesos de la red permanecen congelados.

El [adaptador](../rtx/balance.py) corrige la gravedad proyectada, la carga de las caderas, las referencias articulares y la transición entre levantarse y caminar. Usa contactos del simulador y velocidad de la base. Por tanto, esta parte necesita información adicional a la cámara RGB-D. El ajuste transversal se desactiva al subir de frente porque degradaba el resultado de referencia. Se conserva el [ensayo sin esa restricción](../evidence/terrain-ungated.json). No se recoloca la base para levantarse.

## Comparación emparejada en PhysX

| Condición | Referencia | Con ajuste |
|---|---:|---:|
| Pared | 5/6 | 6/6 |
| Rampa de 10° | 1/8 | 3/8 |
| Rampa de 15° | 0/8 | 0/8 |

[Referencia](../evidence/terrain-base.json) y [política actual](../evidence/terrain-adapted.json). Cada pendiente combina marcha transversal o cuesta arriba, dos direcciones de impulso (90° y 270°) y dos magnitudes (0,22 y 0,36 N·s). Las paredes se prueban a 21, 24 y 28 cm en ambos sentidos. Los ensayos de 24 cm con 0,31 N·s quedaron fuera del entrenamiento. Son casos deterministas y varios se usaron para ajustar la política. Las fracciones describen este banco y no estiman la probabilidad de éxito en escenarios nuevos.

El [evaluador](../rtx/directions.py) exige volver a marcha durante 1,2 s tras la última incorporación, compensar todas las caídas, terminar con más de 10 cm de altura libre, permanecer en la superficie y desplazarse más de 6 cm netos. El desplazamiento puede incluir deslizamiento. Cuatro casos de cada pendiente con el ajuste ya registran caída antes del impulso previsto a los 1,5 s. A 10° las dos nuevas recuperaciones son transversales con 0,36 N·s. A 15° hay dos incorporaciones seguidas de recaída.

## Reproducción

Prepara [Isaac Sim](BALANCE.md) y ejecuta desde la raíz del repositorio.

```bash
uv sync --frozen
DUCK_BASELINE=1 DUCK_AUDIT=1 DUCK_REPORT=build/rtx/base.json ./balance.sh --stress
DUCK_AUDIT=1 DUCK_REPORT=build/rtx/adapted.json ./balance.sh --stress
./balance.sh --train-contact
for phase in brake refine climb stance follow; do
    DUCK_TRAIN="$phase" ./balance.sh --train-contact
done
.venv/bin/python -m rtx.adapt
cmp build/rtx/combined.json models/contact.json
```

El ensamblador mantiene el candidato separado del modelo activo. Los registros `evidence/contact-*.json` incluyen búsquedas descartadas. Las fases experimentales de postura y segundo paso se evalúan por separado y quedan fuera del ensamblado. Si una búsqueda termina sin candidato válido, revisa su registro antes de reutilizar resultados de otra ejecución.

Los diez registros de búsqueda suman 880 episodios. Las dos últimas búsquedas probaron 70 candidatos cada una para la salida a marcha a 15°. La mejor duración antes de recaer en la segunda búsqueda fue 0,82 s. El corte anticipado en entrenamiento evita simular el resto del episodio tras la segunda caída. La evaluación emparejada utiliza el horizonte completo.

## Visor con ventana

```bash
DUCK_SECONDS=20 DUCK_SEED=73 DUCK_CHECK_DEPTH=1 ./balance.sh --stream --angle 45 --output build/rtx/display
.venv/bin/python -m native.stream_report build/rtx/display.json
```

PhysX e inferencia avanzan separados de RTX. Hydra puede procesar imágenes en vuelo. El servidor empareja la pose de cámara con el historial de simulación, rechaza imágenes repetidas y transfiere los datos por dos bloques de memoria compartida. SDL presenta el panel de 1280 × 720 con texto en caché. Se conserva la vista exterior de 960 × 540, la iluminación, los materiales y el perfil DLSS. El modo de cine se mide por separado. Para aislar problemas, usa `DUCK_PIPE=0` para sincronizar Hydra o `DUCK_TK=1` para el visor anterior.

La tasa de presentación cuenta cambios de imagen exterior entre la primera y la última presentación de la ventana mediante el reloj monotónico. No mide el barrido físico de la pantalla. El percentil 95 permite detectar tirones aunque la media alcance 30 FPS. La prueba se realiza en el gimnasio sobre suelo plano con una RTX 4090 Laptop compartida con otro entrenamiento.

El [registro del visor](../evidence/rtx-display.json) contiene 699 decisiones, 698 cambios consecutivos y cero duplicados. Se midieron **34,73 FPS** entre presentaciones durante unos 20 segundos, con factor de tiempo real 0,996. El percentil 95 fue de 54,23 ms frente a los 33,33 ms por imagen que exige una cadencia constante de 30 FPS. El error mediano del plano del suelo en marcha fue 0,53 mm. No se ha medido el modo de cine en esta prueba. La ejecución terminó por tiempo sin alcanzar la meta. Los campos físicos registran dos caídas y dos incorporaciones. El contador de recuperación del planificador es independiente.

Una ejecución previa con entrenamiento simultáneo dio 28,03 FPS. Otro arranque quedó detenido en la inicialización de RTX. Ahora se completa el primer paso síncrono de Replicator antes de habilitar el procesamiento asíncrono. El rendimiento varía con la carga de la GPU. Consulta las [métricas](../evidence/rtx-display-metrics.json) para distinguir la tasa de llegada de la tasa de presentación.

La [grabación independiente](../evidence/rtx-contact.mp4) muestra el gimnasio en suelo plano durante 9,03 s. Se obtuvo sin ventana con la misma semilla y el mismo impulso. Los resultados de pendiente y pared proceden de los registros de PhysX.
