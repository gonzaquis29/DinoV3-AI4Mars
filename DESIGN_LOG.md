# Cuaderno de decisiones

¿Cómo se extienden a Marte (AI4Mars) las features de DINOv3 preentrenado con imágenes web?

## Cómo trabajamos

* **Metodología y diseño:** los decidió el equipo, que también verificó las decisiones (registrado el 28/11/2026). La IA (Claude, Anthropic) aportó propuestas.
* **Implementación:** el equipo automatizó con la IA la escritura del código y el lanzamiento de las corridas en Kaggle, que autorizó.
* **Redacción y resultados:** la IA apoyó con sugerencias, redacción y presentación.

La columna «Apoyo de IA» indica el tipo de apoyo en cada decisión.

Esta es la versión resumida. El registro detallado está en el [historial](https://github.com/gonzaquis29/DinoV3-AI4Mars/blob/d1f78af/DESIGN_LOG.md).

## 1. Estudio por capas (22/10)

| Decisión | Por qué | Apoyo de IA |
|---|---|---|
| Un mismo split para todo el equipo (500 imágenes de validación, 15,564 de entrenamiento; M1, M2 y M3 por separado) | Poder comparar | Código |
| Elegir capa y época solo con validación | No optimizar sobre el test | Código |
| Diferencia «real»: el IC 95 % excluye 0 y \|Δ\| ≥ 0.01; hipótesis escritas antes de correr | No celebrar diferencias triviales | Propuesta, código y redacción |

## 2. Tres preguntas y ronda 1 (02/11)

| Decisión | Por qué | Apoyo de IA |
|---|---|---|
| Preguntar por la apariencia (P1), dónde adaptar (P2) y los errores (P3), solo en AI4Mars | Una pregunta clara; profundidad antes que amplitud | Propuesta y redacción |
| Bootstrap por bloques de 10 imágenes, margen ±0.01 y corrección de Holm | Las imágenes vecinas se parecen | Código |
| LoRA de rango 8 en dos bloques, igual en las tres zonas | Aislar dónde adaptar, no cuánto | Código |
| Piloto con 2,000 imágenes y después las 15,564, registrando las reglas de nuevo | El piloto ya se conocía, y así se declara | Código y redacción |
| Línea base propia: DeepLabV3, 1 semilla, 3 épocas | Quedó subentrenada: limitación declarada | Código |

## 3. Ronda 2 (06–07/11), tras la retroalimentación del profesor

| Decisión | Por qué | Apoyo de IA |
|---|---|---|
| No cambiar las reglas de la ronda 1; releerlas aparte como análisis post hoc | Cambiarlas sería p-hacking | Propuesta y código |
| Crear T (2,000 imágenes) y separar el entrenamiento por al menos 24 h (quedan 12,997) | Con 322 imágenes no había potencia; evitar fuga | Propuesta y código |
| Decoder y decoder + LoRA, con y sin pérdida Lovász, 3 semillas, 16 épocas | Saber qué pieza aporta | Propuesta y código |
| Comparar con lo publicado solo como referencia | Otro split y otra convención | Redacción |

## 4. Ronda 3 y ViT supervisado (23–26/11)

*Estas entradas se reconstruyeron el 26/11 a partir de archivos fechados.*

| Decisión | Por qué | Apoyo de IA |
|---|---|---|
| Mantener el mismo DINOv3; partir T en T_dev (decide) y T_conf (confirma) | Elegir y confirmar en datos distintos, aunque T_conf ya se había usado | Propuesta y código |
| Una mejora entra a la receta si gana ≥ +0.005 en T_dev sin empeorar de forma creíble | Elegir es barato; afirmar exige datos reservados | Propuesta |
| Empezar por lo que no requiere entrenar (sesgo, volteo, multiescala, ensamble) | Lo más barato, con comprobación de integridad | Código y ejecución |
| Probar 1024 px y SegFormer-B3, con 2 semillas y 7 épocas | La brecha estaba en `big_rock`; decidido tras ver M1–M3. El tope de sesión limitó las épocas | Propuesta y ejecución |
| Probar aumento de escala; usar como comparador la variante sin sesgo | Elección post hoc, declarada | Propuesta y código |
| Comparar con un ViT supervisado | Atribuir el resultado al preentrenamiento | Propuesta y código |
| Calcular la confirmación H3 una sola vez y congelarla | La forma de cálculo se fijó antes de calcular, pero después de ver T_conf y M1–M3 | Código y análisis |
| Medir el campo receptivo y visualizar features | Lo exige la fase A | Código y ejecución |

## 5. Cierre (25–28/11)

| Decisión | Por qué | Apoyo de IA |
|---|---|---|
| Revisión metodológica del artículo | Quitar afirmaciones sin respaldo | Revisión |
| Resultado principal: la receta registrada (0.688 / 0.739 / 0.939) | La variante sin sesgo es mayor, pero post hoc | Propuesta y redacción |
| Volver a ejecutar los análisis antes de entregar | Las 11 tablas y veredictos regenerados salieron iguales | Ejecución |

## Lo que esperábamos y lo que pasó

| Pregunta | Esperábamos | Obtuvimos | Veredicto |
|---|---|---|---|
| Ronda 1: ¿la apariencia no afecta? (M1) | Equivalente | −0.006 a +0.001 | Inconcluso |
| Ronda 1: ¿el desenfoque baja el resultado? (M1) | Caída real | −0.002 | Inconcluso |
| Ronda 1: ¿adaptar tarde es mejor? (M1) | Sí | −0.000 | Inconcluso |
| ¿Se acierta más donde confirman 3 expertos? (M1) | ≥ +0.05 | +0.315 | Se cumple |
| ¿Cambiar la apariencia afecta? (T) | Equivalente o leve caída | −0.010 a −0.001 | No confirmado (CLAHE baja) |
| ¿Adaptar tarde es mejor? (T) | 0 a +0.01 | +0.033 | Se cumple, más de lo esperado |
| ¿Lovász mejora `big_rock` con menos falsos positivos? | ≥ +0.02 y menos | +0.024, con más | Mecanismo no confirmado |
| ¿Ensamble, multiescala y sesgo suman? (T_dev) | +0.006 a +0.015 | +0.009 | Entra a la receta |
| ¿La receta se confirma? (T_conf) | Diferencia real | +0.009 | No cumple (menor que 0.01) |
| ¿1024 px mejora? (T_dev) | +0.005 a +0.02 | −0.008 | Inconcluso |
| ¿El aumento de escala se adopta? (T_dev) | Si gana ≥ +0.005 | +0.004 | No se adopta |

Intervalos y reglas completas: `notebooks/estudio_principal/hipotesis_*.json` y `results/estudio_principal/`.

## Lo que salió mal

* El piloto de 2,000 imágenes se presentó sin avisar al principio que difería del póster.
* Dos lanzamientos fallaron en Kaggle por errores del código, visibles solo al terminar.
* En la ronda 2 se lanzaron entrenamientos largos sin una prueba corta previa.
* La ronda 3 no se anotó en su momento.
* Quedaron sin ejecutar 768 px y tres formas de adaptación registradas; el motivo no se anotó.
