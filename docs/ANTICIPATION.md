# Preparación del apoyo y selección por deslizamiento

## Diagnóstico

Comparación descriptiva de las referencias de cada ronda. Cada bloque reúne ocho controladores evaluados, con 384 ensayos por ronda en el costado 2 a −15°. Se usan semillas distintas y pueden repetirse pesos. La comparación no estima el efecto causal de un ajuste.

| Rondas | Estables | Marcha válida | Válida sin arrastre prolongado | Sin picos |
|---|---:|---:|---:|---:|
| 29–36 | 1730 | 914 | 117 | 0 |
| 37–44 | 1707 | 1026 | 109 | 0 |

La marcha válida mejoró de 29,75 % a 33,40 %, pero la marcha sin arrastre prolongado bajó del 3,81 % al 3,55 %. La referencia de la ronda 45 superó 138 pruebas en el grupo prioritario y el candidato superó 139. No hubo marchas estrictas. Los [registros de cada ronda](../evidence/anticipation/) permiten separar la referencia, la propuesta y los perfiles seleccionados.

## Cambio de estrategia

Desde la ronda 46, se entrenan ocho parámetros adicionales cuando la base se acerca a la vertical y la suela más próxima está a menos de 45 mm del plano. El controlador combina el objetivo articular con la postura medida y corrige el balanceo, el cabeceo, la flexión y el ángulo del tobillo. La corrección tras detectar la recuperación decae durante 12 ciclos de 20 ms. Los perfiles de 30 y 38 parámetros mantienen sus coeficientes y reciben ceros en los campos nuevos. Solo se modifican objetivos articulares.

Las primeras cuatro generaciones se concentran en la aproximación y el contacto. Las ocho siguientes vuelven a ajustar conjuntamente la incorporación y la marcha. Los 32 candidatos se someten a ocho caídas por condición y a 24 en el costado 2 a −15°. Se reutiliza el actor PPO entrenado y congelado. La búsqueda evolutiva ajusta los parámetros de control.

A partir de la ronda 47 se reserva una segunda plaza de selección para un perfil con menos deslizamiento en las marchas válidas, si conserva al menos el 65 % de los aciertos del líder y mejora su indicador de apoyo. Ambos entran en la selección con nuevas caídas. El umbral del 65 % solo afecta a la exploración. El controlador desplegado en el entrenamiento sigue exigiendo que no disminuyan los tres recuentos de éxito.

La evaluación conserva 384 caídas por grupo, siete segundos por ensayo, el umbral de 3 cm/s y las condiciones de marcha [anteriores](ADAPTIVE.md). El objetivo exige dos evaluaciones consecutivas de los mismos pesos con al menos 358 éxitos estrictos en cada grupo. Ningún pico de velocidad en carga puede exceder el límite durante el intervalo evaluado.

## Resultado de las dos primeras comparaciones

| Ronda y semilla de evaluación | Costado 2, −15° | Sin arrastre prolongado | Mediana de pico inicial en casos válidos | Selección para este grupo |
|---|---:|---:|---:|---|
| 46 · 5140 | 126 → 125 | 16 → 8 | 0,888 → 0,954 m/s | Anterior |
| 47 · 5143 | 126 → 129 | 16 → 20 | 0,892 → 0,918 m/s | Candidato |

En la ronda 47 se ganaron 65 casos y se perdieron 62 en la condición prioritaria. El saldo de tres no demuestra una mejora generalizable. Las medianas de los picos se calculan sobre los éxitos de cada controlador, que no siempre son los mismos. El pico inicial corresponde a las primeras 15 muestras del intervalo estable. La mediana del pico posterior bajó de 0,202 a 0,194 m/s. La cifra de éxitos sin picos permaneció en cero.

Los perfiles de 1/+15 y 2/+15 se rechazaron porque perdían casos sin arrastre prolongado, pese a sumar más marchas válidas. Las [trazas](../evidence/anticipation/47/) corresponden al candidato antes de la selección y a su referencia. Los [pesos seleccionados](../evidence/anticipation/round-47.json) se prueban juntos en la ronda posterior.

Para recalcular, ejecutar `.venv/bin/python -m lab.impact_audit evidence/anticipation/47 evidence/anticipation/47/baseline`. El comando comprueba las métricas por episodio frente a las trazas antes de separar los picos iniciales y posteriores.
