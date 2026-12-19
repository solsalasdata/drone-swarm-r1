# Resultados experimentales (reproducibles)

Los números publicados proceden de los CSV históricos de `results/eval/` (`reactiva-v1`); no se reemplazaron con la nueva dinámica experimental. Para reentrenar y ejecutar el protocolo actualizado (entre 1 y 2 h en 4 núcleos de CPU):

```bash
./reproducir.sh
```

O solo la evaluación, con los modelos ya entrenados de `models/`:

```bash
python evaluate.py                         # corrida aislada en runs/eval/
python evaluate_seeds.py --dynamics reactiva-v1  # comparación publicada de semillas
```

**Protocolo histórico.** 100 episodios por escenario y método, emparejados por semilla inicial (10000 a 10099). El mapa, las metas y los sorteos se emparejan, pero los obstáculos rebotan al encontrar un dron: las trayectorias pueden divergir según las acciones. Los intervalos de la tabla general son nominales (95%, ±1,96·σ/√n). Las políticas DRL se ejecutan de forma estocástica con la semilla de muestreo fijada por episodio.

**Protocolo actualizado.** `exogena-v2` usa las mismas trayectorias de obstáculos por escenario y semilla, sin consultar posiciones ni acciones de los drones. Si un obstáculo termina el paso en la celda de un dron activo, se registra contacto sin alterar la trayectoria ni la posición del dron; puede haber solapamiento temporal y el contacto se vuelve a contar si persiste en el siguiente paso. El LIDAR usa ruido por episodio, paso y dron, independiente del orden de lectura. `--dynamics reactiva-v1` conserva el simulador anterior y no restablece el catálogo histórico de modelos. Entrenamiento, Pygame y los visores mantienen la dinámica histórica; la corrida v2 mide transferencia de checkpoints.

Cada corrida guarda versiones, commit, estado del árbol, configuraciones, semillas y hashes SHA-256 en `manifest.json`. Los CSV registran semilla y checkpoint por episodio. `--allow-partial` permite un subconjunto o checkpoints ausentes, los declara en el manifiesto y nunca mezcla resultados existentes. El resumen separa éxito (con IC binomial exacto), duración hasta el éxito o corte y tiempo de los casos exitosos.

**Presupuesto de entrenamiento** (CPU, sin GPU): PPO 1.000.000 de pasos por modelo (~8 min); MAPPO / IPPO 800.000 pasos de entorno (~13 a 20 min, 4 a 6 drones).

**Métodos comparados.**
- **PPO**: un dron, Stable-Baselines3, red 128×128.
- **MAPPO**: enjambre, actor compartido con observación local y crítico centralizado con el estado global (CTDE).
- **IPPO**: igual que MAPPO pero con crítico local (ablación: mide cuánto aporta el crítico centralizado).
- **PPO + mapa / MAPPO + mapa**: las mismas redes, con 4 entradas más en la observación: para cada dirección (arriba, abajo, izquierda, derecha), cuánto cambia la distancia BFS a la meta sobre el mapa **estático** conocido (recortada a [−1, 1]; +1 si la dirección está bloqueada). Se calcula desde la posición estimada (con ruido, si el GPS es ruidoso) y no incluye obstáculos móviles ni otros drones: equivale a un plano de vuelo precargado, que el agente puede seguir o no. Los modelos con mapa se entrenan igual que los otros (`--mapa` en `train.py` y `train_mappo.py`).
- **A\* reactivo (estado global privilegiado, `astar`)**: usa mapa estático y posiciones reales de los obstáculos móviles y otros drones, aun con sensores ruidosos. Usa su propia posición estimada y planifica por dron, no rutas conjuntas. No es un control de igual observación para DRL local.
- **A\* plan fijo**: calcula una sola ruta al despegar con el mapa estático y la sigue sin volver a buscar, como un plan de vuelo precargado. Si el GPS ruidoso lo saca de la ruta, vuelve a ella por pasos libres de obstáculos fijos, sin retroceder en el avance. Es la línea base "heurística determinista" más cercana a la que describe la tesis.

> Importante: es una simulación de grilla 2D, no AirSim. Las cifras no se pueden comparar uno a uno con la Tabla 7.4 de la tesis; sirven para validar las hipótesis con un experimento reproducible.

Salta es una reconstrucción **visual**, no un nuevo escenario de evaluación.
El revoque, el clima y el cableado decorativo no afectan colisiones, trayectorias
ni sensores. Los cables y aves de los episodios representan obstáculos del
simulador; las tendidas decorativas están fuera del espacio de vuelo.

---

## 1. Tabla general

Éxito = todos los drones llegan a su meta antes del límite de pasos. Tiempo de misión en pasos (si falla, cuenta el límite). "ms/decisión" es el tiempo de cómputo por dron y por paso, en CPU.

| Escenario | Método | Éxito | Colisiones / episodio | Tiempo de misión | ms/decisión |
|---|---|---|---|---|---|
| estatico | PPO | 98% | 0,00 | 14,2 ± 1,8 | 0,57 |
| estatico | PPO + mapa | 100% | 0,00 | 10,5 ± 0,5 | 0,57 |
| estatico | A\* reactivo | 100% | 0,00 | 10,5 ± 0,5 | 0,15 |
| estatico | A\* plan fijo | 100% | 0,00 | 10,5 ± 0,5 | 0,04 |
| dinamico | PPO | 99% | 0,47 ± 0,30 | 16,0 ± 1,9 | 0,81 |
| dinamico | PPO + mapa | 100% | 0,22 ± 0,11 | 11,8 ± 1,0 | 0,50 |
| dinamico | A\* reactivo | 100% | 0,29 ± 0,12 | 10,6 ± 0,6 | 0,15 |
| dinamico | A\* plan fijo | 99% | 4,37 ± 1,58 | 13,9 ± 1,7 | 0,05 |
| ruido_gps | PPO | 97% | 1,13 ± 0,41 | 22,0 ± 2,7 | 0,61 |
| ruido_gps | PPO + mapa | 99% | 0,74 ± 0,20 | 18,2 ± 1,8 | 0,60 |
| ruido_gps | A\* reactivo | 97% | 6,48 ± 1,59 | 23,3 ± 2,6 | 0,09 |
| ruido_gps | A\* plan fijo | 96% | 6,80 ± 1,34 | 26,3 ± 2,5 | 0,10 |
| ruido_kalman | PPO | 97% | 1,35 ± 0,49 | 20,6 ± 2,4 | 0,73 |
| ruido_kalman | PPO + mapa | 100% | 0,53 ± 0,19 | 14,7 ± 1,3 | 0,75 |
| ruido_kalman | A\* reactivo | 100% | 2,82 ± 0,89 | 13,7 ± 1,2 | 0,15 |
| ruido_kalman | A\* plan fijo | 98% | 6,16 ± 1,83 | 17,1 ± 2,1 | 0,09 |
| no_visto_grande | PPO | 87% | 7,51 ± 4,84 | 37,1 ± 7,1 | 0,66 |
| no_visto_grande | PPO + mapa | 100% | 0,46 ± 0,18 | 19,6 ± 1,7 | 0,58 |
| no_visto_grande | A\* reactivo | 100% | 1,00 ± 0,84 | 18,8 ± 1,5 | 0,20 |
| no_visto_grande | A\* plan fijo | 100% | 5,50 ± 1,62 | 20,8 ± 1,8 | 0,04 |
| no_visto_muros | PPO | 72% | 2,26 ± 1,88 | 45,9 ± 7,2 | 0,59 |
| no_visto_muros | PPO + mapa | 100% | 0,17 ± 0,11 | 16,1 ± 1,5 | 0,56 |
| no_visto_muros | A\* reactivo | 100% | 0,71 ± 0,43 | 15,2 ± 1,2 | 0,17 |
| no_visto_muros | A\* plan fijo | 99% | 3,24 ± 2,05 | 17,4 ± 2,4 | 0,03 |
| no_visto_rapido | PPO | 96% | 1,32 ± 0,40 | 19,3 ± 2,4 | 0,60 |
| no_visto_rapido | PPO + mapa | 100% | 0,68 ± 0,21 | 14,8 ± 1,6 | 0,55 |
| no_visto_rapido | A\* reactivo | 99% | 1,61 ± 1,08 | 13,0 ± 1,4 | 0,16 |
| no_visto_rapido | A\* plan fijo | 97% | 6,61 ± 1,95 | 15,7 ± 2,0 | 0,04 |
| colaborativo (4 drones) | MAPPO | 78% | 0,68 ± 0,21 | 40,8 ± 2,8 | 0,16 |
| colaborativo | MAPPO + mapa | 95% | 0,51 ± 0,24 | 36,0 ± 2,1 | 0,17 |
| colaborativo | IPPO | 80% | 0,88 ± 0,24 | 39,9 ± 2,7 | 0,13 |
| colaborativo | A\* reactivo | 97% | 1,45 ± 0,91 | 17,2 ± 1,8 | 0,09 |
| colaborativo | A\* plan fijo | 62% | 47,71 ± 11,95 | 32,6 ± 4,3 | 0,02 |
| show_luces (6 drones, formación V) | MAPPO | 74% | 0,64 ± 0,24 | 50,1 ± 1,7 | 0,11 |
| show_luces | MAPPO entrenado en 'colaborativo' | 45% | 1,27 ± 0,27 | 53,1 ± 1,9 | 0,11 |
| show_luces | MAPPO + mapa | 77% | 0,74 ± 0,19 | 48,0 ± 1,8 | 0,12 |
| show_luces | MAPPO + mapa entrenado en 'colaborativo' | 79% | 1,41 ± 0,64 | 41,6 ± 2,6 | 0,13 |
| show_luces | IPPO | 76% | 2,18 ± 0,35 | 47,3 ± 2,2 | 0,12 |
| show_luces | A\* reactivo | 99% | 2,19 ± 0,36 | 19,2 ± 1,1 | 0,11 |
| show_luces | A\* plan fijo | 46% | 48,31 ± 9,54 | 40,3 ± 4,3 | 0,02 |
| no_visto_enjambre | MAPPO | 71% | 1,82 ± 0,80 | 48,3 ± 3,6 | 0,16 |
| no_visto_enjambre | MAPPO + mapa (entrenado en colaborativo) | 83% | 1,27 ± 0,40 | 41,0 ± 3,5 | 0,17 |
| no_visto_enjambre | IPPO | 74% | 2,94 ± 1,33 | 44,1 ± 3,7 | 0,16 |
| no_visto_enjambre | A\* reactivo | 99% | 2,04 ± 1,28 | 17,0 ± 1,9 | 0,09 |
| no_visto_enjambre | A\* plan fijo | 28% | 63,12 ± 9,08 | 54,2 ± 5,0 | 0,01 |

En show_luces, la fila "IPPO" es el modelo IPPO entrenado en 'colaborativo' y aplicado sin reentrenar. Una política aleatoria logra entre 0% y 9% de éxito en todos los escenarios (ver `results/eval/resumen.csv`).

![Comparación un dron](results/figures/comparacion_un_dron.png)
![Comparación enjambre](results/figures/comparacion_enjambre.png)
![Curvas de aprendizaje](results/figures/curvas_aprendizaje.png)

---

## 2. Hipótesis

Las tablas conservan los p **nominales** del CSV histórico. El reanálisis exploratorio usa los episodios publicados, t pareada para diferencias medias (prueba exacta de signos para diferencias constantes no nulas), McNemar exacta para éxito y, para H1, un contraste unilateral de `colisiones_DRL − 0,7 × colisiones_A*` cuando la media base es positiva y el contraste es calculable. Los p ajustados de H1/H2 y del contraste pareado de H4 aplican Holm a los 229 contrastes finitos de ese reanálisis; los IC de diferencia son nominales, no simultáneos. La corrección no convierte un reanálisis retrospectivo en validación confirmatoria.

```bash
mkdir -p runs
python -c "import pandas as pd; from evaluate import statistics; statistics(pd.read_csv('results/eval/episodios.csv'), historical=True).to_csv('runs/contrastes_historicos.csv', index=False)"
```

### H1: el DRL reduce las colisiones al menos un 30% → **hay evidencia en contrastes específicos, no en todos los escenarios**

| Comparación | Colisiones DRL | Colisiones A\* | Cambio | p (t pareada) |
|---|---|---|---|---|
| dinamico, vs A\* plan fijo | 0,47 | 4,37 | −89% | < 0,001 |
| ruido_gps, vs A\* plan fijo | 1,13 | 6,80 | −83% | < 0,001 |
| colaborativo, vs A\* plan fijo | 0,68 | 47,71 | −99% | < 0,001 |
| show_luces, vs A\* plan fijo | 0,64 | 48,31 | −99% | < 0,001 |
| ruido_gps, vs A\* reactivo | 1,13 | 6,48 | −83% | < 0,001 |
| ruido_kalman, vs A\* reactivo | 1,35 | 2,82 | −52% | 0,002 |
| show_luces, vs A\* reactivo | 0,64 | 2,19 | −71% | < 0,001 |
| colaborativo, vs A\* reactivo | 0,68 | 1,45 | −53% | 0,11 (no significativo) |
| dinamico, vs A\* reactivo | 0,47 | 0,29 | +62% | 0,28 (no significativo) |
| no_visto_grande, vs A\* reactivo | 7,51 | 1,00 | mucho peor | 0,01 |

Con la variante con mapa (mismos 100 episodios):

| Comparación | Colisiones DRL + mapa | Colisiones A\* | Cambio | p (t pareada) |
|---|---|---|---|---|
| dinamico, vs A\* plan fijo | 0,22 | 4,37 | −95% | < 0,001 |
| no_visto_grande / muros / rapido, vs A\* plan fijo | 0,46 / 0,17 / 0,68 | 5,50 / 3,24 / 6,61 | −92% / −95% / −90% | ≤ 0,004 |
| colaborativo / show / no_visto_enjambre, vs A\* plan fijo | 0,51 / 0,74 / 1,27 | 47,71 / 48,31 / 63,12 | −98% a −99% | < 0,001 |
| ruido_gps, vs A\* reactivo | 0,74 | 6,48 | −89% | < 0,001 |
| ruido_kalman, vs A\* reactivo | 0,53 | 2,82 | −81% | < 0,001 |
| no_visto_muros, vs A\* reactivo | 0,17 | 0,71 | −76% | 0,007 |
| show_luces, vs A\* reactivo | 0,74 | 2,19 | −66% | < 0,001 |
| colaborativo, vs A\* reactivo | 0,51 | 1,45 | −65% | 0,052 (no significativo) |
| dinamico / grande / rapido, vs A\* reactivo | 0,22 / 0,46 / 0,68 | 0,29 / 1,00 / 1,61 | −24% / −54% / −58% | 0,21 / 0,20 / 0,09 (no significativos) |

Contra el plan fijo, PPO sin mapa empeoró en la grilla grande (7,51 frente a 5,50) y en estático 0 frente a 0 no permite calcular una reducción porcentual. Ejemplos que sí respaldan el umbral del 30% tras Holm: PPO con mapa contra el plan fijo en dinámico (p ajustado ≈ 0,000094; IC 95% de la diferencia absoluta: [−5,72; −2,58]) y contra A* reactivo con GPS ruidoso (p ajustado < 0,001). La ausencia de diferencia significativa no establece equivalencia.

### H2: el DRL reduce el tiempo de misión → **no hay una reducción general** (actualizado en la sección 7.3: con recompensa por tiempo, el enjambre empata con A\* reactivo)

Sin mapa, A\* reactivo es más rápido en casi todos los escenarios (dinámico 10,6 vs 16,0 pasos; colaborativo 17,2 vs 40,8) y PPO solo le gana a A\* con plan fijo con GPS ruidoso (22,0 vs 26,3, −16%, p = 0,012).

La información del mapa estático corrige el principal motivo de lentitud (los desvíos y callejones sin salida). Con un dron, PPO + mapa:

| Escenario | PPO + mapa | A\* plan fijo | Cambio | p | A\* reactivo | Cambio | p |
|---|---|---|---|---|---|---|---|
| dinamico | 11,8 | 13,9 | −15% | 0,004 | 10,6 | +12% | 0,001 |
| ruido_gps | 18,2 | 26,3 | −31% | < 0,001 | 23,3 | −22% | < 0,001 |
| ruido_kalman | 14,7 | 17,1 | −14% | 0,006 | 13,7 | +7% | 0,10 (n.s.) |
| no_visto_grande | 19,6 | 20,8 | −5% | 0,13 (n.s.) | 18,8 | +5% | 0,17 (n.s.) |
| no_visto_muros | 16,1 | 17,4 | −7% | 0,22 (n.s.) | 15,2 | +7% | < 0,001 |
| no_visto_rapido | 14,8 | 15,7 | −6% | 0,38 (n.s.) | 13,0 | +13% | 0,02 |

En el enjambre, MAPPO + mapa baja el tiempo frente a MAPPO (colaborativo 40,8 → 36,0, −12%, p = 0,004) pero sigue siendo unas 2 veces más lento que A\* reactivo (17,2 pasos). Frente a A\* con plan fijo solo es más rápido en el enjambre no visto (41,0 vs 54,2, −24%, p < 0,001); en colaborativo la diferencia no es significativa y en el show es 19% más lento. Los drones DRL ceden el paso y esperan, lo que reduce choques pero alarga la misión.

La columna histórica `tiempo_mision` mide duración hasta éxito o corte, no tiempo de misión completada. En GPS ruidoso, PPO con mapa vs. A* reactivo tuvo 99% vs. 97% de éxito; la diferencia hasta éxito o corte fue −5,17 pasos (IC 95% [−7,99; −2,35], p Holm = 0,0533). En los 96 pares en que ambos tuvieron éxito, la diferencia fue −4,52 pasos. En colaborativo, MAPPO con mapa vs. A* reactivo tuvo 95% vs. 97% de éxito y fue 18,68 pasos más lento en los 92 pares con doble éxito. Este subconjunto seleccionado por resultado es descriptivo.

### H3: la fusión de sensores con Kalman da robustez frente al ruido → **se observa una mejora para A*, no se aísla el efecto en PPO**

Con el mismo ruido de GPS en ambos casos (misma secuencia aleatoria):
- Error medio de posición: 1,24 celdas con GPS crudo → 0,47–0,51 con Kalman (−60%).
- A\* reactivo: colisiones 6,48 → 2,82 (−56%), tiempo 23,3 → 13,7 pasos (−41%) y éxito 97% → 100%.
- PPO: 97% de éxito en ambos casos y colisiones similares (1,13 vs 1,35).
- PPO + mapa: la pista se calcula desde la posición estimada; con el checkpoint entrenado con Kalman se observan colisiones 0,74 → 0,53 y tiempo 18,2 → 14,7 pasos, con 99% → 100% de éxito.
- A\* con plan fijo también mejora con Kalman, sobre todo en tiempo: éxito 96% → 98%, colisiones 6,80 → 6,16 y tiempo 26,3 → 17,1 pasos (−35%).

Los PPO históricos con GPS crudo y Kalman son checkpoints entrenados por separado. La nueva matriz cruza cada checkpoint con ambos sensores; permite comparar el cambio de sensor manteniendo el modelo fijo.

### H4: más de 80% de éxito en escenarios no vistos → **4 de 5 estimaciones con mapa superan 80%; el resultado del enjambre no es concluyente** (actualizado en la sección 7.4: con recompensa por tiempo, 5 de 5 superan 80%)

| Escenario no visto | Modelo (entrenado en) | Sin mapa | Con mapa | Con mapa, media en 3 semillas | ¿> 80% con mapa? |
|---|---|---|---|---|---|
| no_visto_rapido (obstáculos más rápidos y más numerosos) | PPO (dinamico) | 96% | 100% | 99,3% | Sí |
| no_visto_grande (grilla 16×16, más densa) | PPO (dinamico) | 87% | 100% | 100% | Sí |
| no_visto_muros (muros con huecos) | PPO (dinamico) | 72% | 100% | 100% | Sí |
| no_visto_enjambre (formación en cuadrado, más obstáculos) | MAPPO (colaborativo) | 71% | 83% | 80,7% | Sí |
| show_luces (6 drones, formación V) | MAPPO (colaborativo) | 45% | 79% | 79,7% | No (en el límite) |

Para los tres escenarios de un dron con mapa, 100/100 da IC binomial exacto 95% [96,4%; 100%] y p ajustado ≈ 1,02×10⁻⁹ en la familia separada de cinco pruebas unilaterales contra 80% para modelos con mapa de semilla 0. Los IC del enjambre no visto [74,2%; 89,8%] y del show transferido [69,7%; 86,5%] incluyen 80% (p Holm 0,542 y 0,654). Estos IC miden variación por episodio para checkpoints fijos, no incertidumbre entre entrenamientos. El salto de 71% a 83% en enjambre no visto tiene p McNemar nominal 0,05010 y ajustado 1,00.

---

## 3. Variabilidad entre semillas de entrenamiento

Tres entrenamientos independientes de cada variante de la tabla (semillas 0, 1 y 2), 100 episodios por checkpoint y escenario (`results/eval/semillas_resumen.csv`). IPPO s1/s2 se entrenaron con los parámetros de `reproducir.sh` (presupuesto de 800.000 pasos de entorno, igual que MAPPO; el último rollout termina en 800.768). Las filas nuevas de IPPO se calcularon con una corrida completa de `evaluate_seeds.py --dynamics reactiva-v1` (5.700 episodios), que también reprodujo las otras filas publicadas sin reemplazarlas.

| Modelo | Escenario | Éxito (media ± desvío) | Colisiones | Tiempo |
|---|---|---|---|---|
| PPO dinamico | dinamico | 97,0% ± 2,0 | 0,63 ± 0,17 | 17,3 ± 1,5 |
| PPO dinamico | no_visto_grande | 87,3% ± 0,6 | 6,90 ± 0,55 | 36,5 ± 0,6 |
| PPO dinamico | no_visto_muros | 68,3% ± 4,0 | 2,19 ± 0,28 | 47,6 ± 2,8 |
| PPO dinamico | no_visto_rapido | 97,0% ± 1,0 | 1,21 ± 0,19 | 19,0 ± 0,9 |
| MAPPO colaborativo | colaborativo | 82,0% ± 3,5 | 0,84 ± 0,25 | 38,9 ± 1,7 |
| MAPPO colaborativo | show_luces (transferido) | 53,7% ± 7,5 | 1,79 ± 0,48 | 50,1 ± 2,7 |
| MAPPO colaborativo | no_visto_enjambre | 70,3% ± 6,0 | 2,11 ± 0,46 | 48,2 ± 2,4 |
| PPO + mapa dinamico | dinamico | 99,7% ± 0,6 | 0,34 ± 0,13 | 12,1 ± 0,3 |
| PPO + mapa dinamico | no_visto_grande | 100% ± 0 | 0,42 ± 0,10 | 19,3 ± 0,4 |
| PPO + mapa dinamico | no_visto_muros | 100% ± 0 | 0,17 ± 0,04 | 16,0 ± 0,3 |
| PPO + mapa dinamico | no_visto_rapido | 99,3% ± 0,6 | 0,85 ± 0,15 | 15,2 ± 0,4 |
| MAPPO + mapa colaborativo | colaborativo | 94,7% ± 0,6 | 0,87 ± 0,34 | 34,6 ± 1,3 |
| MAPPO + mapa colaborativo | show_luces (transferido) | 79,7% ± 1,2 | 1,40 ± 0,40 | 43,7 ± 1,9 |
| MAPPO + mapa colaborativo | no_visto_enjambre | 80,7% ± 2,5 | 1,40 ± 0,23 | 41,6 ± 2,1 |
| IPPO colaborativo | colaborativo | 83,7% ± 3,2 | 1,18 ± 0,30 | 38,8 ± 2,0 |
| IPPO colaborativo | show_luces (transferido) | 68,3% ± 6,7 | 1,97 ± 0,18 | 47,2 ± 0,5 |
| IPPO colaborativo | no_visto_enjambre | 71,0% ± 3,0 | 2,81 ± 0,50 | 45,9 ± 2,2 |

La variante con mapa también es más estable entre semillas (desvíos de éxito de 0 a 2,5 puntos, contra 0,6 a 7,5 sin mapa).

---

## 4. Ablaciones

**Crítico centralizado (MAPPO) vs crítico local (IPPO).** Con tres semillas y sin pista de mapa, IPPO obtuvo 83,7% frente a 82,0% en colaborativo, 71,0% frente a 70,3% en el enjambre no visto y 68,3% frente a 53,7% al transferirse al show de luces. IPPO registró más colisiones medias en los tres escenarios. Son comparaciones descriptivas con tres entrenamientos por variante; no establecen una ventaja general de ninguno de los críticos.

**Información global del mapa (pista BFS).** En los checkpoints históricos destacan los aumentos de 72% a 100% en muros (p Holm ≈ 0,000001), de 87% a 100% en la grilla grande y de 78% a 95% en colaborativo. El salto de 71% a 83% en enjambre no visto no se sostiene tras ajuste. En el show de luces el cambio de 74% a 77% con entrenamiento propio no demuestra equivalencia; al transferir desde colaborativo se observa 45% a 79%. En dinámico la duración hasta éxito o corte baja de 16,0 a 11,8 pasos para esos checkpoints.

**Memoria de celdas visitadas.** Agregar a la observación una capa con las celdas que el dron ya visitó mejoró la generalización. Esta comparación se midió con una versión anterior del simulador (antes de separar los generadores aleatorios), con el mismo protocolo de 100 episodios:

| Escenario | Sin memoria | Con memoria |
|---|---|---|
| dinamico (PPO) | 98% | 99% |
| no_visto_grande (PPO) | 83% | 87% |
| no_visto_muros (PPO) | 42% | 58% |
| colaborativo (MAPPO) | 73% | 84% |
| no_visto_enjambre (MAPPO) | 57% | 67% |

---

## 5. Comparación con las cifras de la tesis (Tabla 7.4 y slides)

| Afirmación en la tesis | Medido aquí | Comentario |
|---|---|---|
| Éxito del 92% | 97–99% con un dron (100% con mapa); 78–80% en enjambre de 4 (95% con mapa); 74–77% en el show de 6 | Con un dron y en el enjambre con mapa se supera; en el show queda por debajo |
| Colisiones −81% (4,2 → 0,8) | −78% a −99% vs A\* plan fijo; −52% a −83% vs A\* reactivo con ruido o en el show; sin diferencia significativa vs A\* reactivo en dinámico y colaborativo | Se reproduce frente al heurístico con plan fijo |
| Tiempo de misión −22% vs A\* | Con mapa y un dron: −14% a −31% vs A\* plan fijo (3 escenarios) y −22% vs A\* reactivo con GPS ruidoso; en el resto, igual o más lento; el enjambre es ~2 veces más lento que A\* reactivo | Se reproduce solo con un dron |
| 85% de eficacia en escenario no visto | Sin mapa: 96%, 87%, 72%, 71%, 45%. Con mapa: 100%, 100%, 100%, 83%, 79% | Con mapa, tres estimaciones superan el 85%; no equivale a validar en AirSim |
| Planificación 45 → 18 ms | PPO ~0,5–0,75 ms/decisión (MAPPO ~0,1 ms), A\* 0,03–0,2 ms en grillas de 10 a 16 celdas | En grillas pequeñas A\* es más rápido; el costo de A\* crece con el tamaño del mapa y el de la red no |

## 6. Limitaciones

- Grilla 2D discreta para el entrenamiento. La segunda etapa agrega una validación en física 3D (PyBullet, punto masa con empuje limitado y viento), no un simulador de vuelo completo como AirSim.
- Sin la pista del mapa, la política solo ve una ventana local de 7×7 y falla en laberintos y muros largos. La variante con mapa supone que el mapa estático se conoce de antemano (como en un show de luces o un depósito), lo que no vale para exploración de zonas desconocidas.
- En el enjambre, el DRL con recompensa por tiempo empata con A\* reactivo con estado global privilegiado en colaborativo y con 8 drones, pero no lo supera, y sigue siendo más lento en el show y en el enjambre no visto (ver sección 7).
- Presupuestos de entrenamiento chicos (≤ 3M de pasos) por correr en CPU.
- No se modela energía de batería; el largo de la ruta (`largo_ruta` en los CSV) sirve como aproximación.

---

## 7. Segunda etapa: mejoras del enjambre

Esta etapa ataca los dos puntos que quedaron abiertos (H2 en el enjambre y el show de luces en H4), escala el enjambre, valida las políticas en una capa física 3D y mide qué aporta cada componente. Mismo protocolo: 100 episodios pareados (semillas 10000 a 10099), t pareada y McNemar exacta, α = 0,05; las variantes nuevas se confirman con 3 semillas de entrenamiento.

```bash
python evaluate_mejoras.py --jobs 4   # results/mejoras/
python evaluate_3d.py --jobs 4        # results/fisica3d/
python ablacion.py --jobs 4           # results/ablacion/
python figuras_mejoras.py             # results/figures/
python videos.py                      # results/videos/
```

### 7.1 Diagnóstico: por qué el enjambre era lento

Con MAPPO + mapa, cada dron tardaba en promedio 2,2 veces el camino mínimo (A\* reactivo: 1,3) y elegía "quedarse quieto" en el 21% de sus decisiones (A\*: 0%). No era falta de entrenamiento (la duración se estancaba en ~35 pasos desde los 100.000 pasos) sino la recompensa: con −0,1 por paso y −5 por choque, esperar era casi gratis y arriesgarse cerca de obstáculos móviles, caro. La política aprendió a ser prudente.

### 7.2 Variantes probadas (`train_mappo.py`)

- **Recompensa por tiempo** (`--paso`): costo por paso de −0,3, −0,5 o −1,0 en lugar de −0,1.
- **Comunicación** (`--comm`): cada dron difunde la celda a la que planea moverse (la que indica su pista de mapa) y sus vecinos la ven como un sexto canal de la ventana local.
- **Currículum** (`--curriculum`): escenarios variados en cada episodio, de 2 a 6 drones (la cantidad máxima crece durante el primer 60% del entrenamiento), con obstáculos, velocidad, metas al azar o en línea y distancia sorteados. Nunca usa formaciones en V ni en cuadrado, para que el show y el enjambre no visto sigan siendo no vistos.
- **Más entrenamiento**: comunicación + tiempo con 3.000.000 de pasos en vez de 800.000.

Todas parten de MAPPO + mapa y se entrenan en 'colaborativo' (4 drones), salvo el currículum.

| Escenario | Método | Éxito | Colisiones | Tiempo de misión |
|---|---|---|---|---|
| colaborativo | MAPPO + mapa (etapa 1) | 95% | 0,51 ± 0,24 | 36,0 ± 2,2 |
| colaborativo | + tiempo (−0,3) | 99% | 0,67 ± 0,22 | 25,0 ± 1,9 |
| colaborativo | + tiempo (−0,5) | 98% | 0,87 ± 0,33 | 20,8 ± 1,8 |
| colaborativo | **+ tiempo (−1,0)** | **99%** | **0,74 ± 0,24** | **17,0 ± 1,3** |
| colaborativo | + comunicación | 87% | 0,53 ± 0,20 | 38,6 ± 2,4 |
| colaborativo | + comunicación + tiempo (−0,3) | 96% | 0,54 ± 0,20 | 25,0 ± 2,1 |
| colaborativo | + com. + tiempo, 3M pasos | 94% | 0,37 ± 0,14 | 26,1 ± 2,1 |
| colaborativo | + currículum | 90% | 0,89 ± 0,30 | 39,3 ± 2,2 |
| colaborativo | + tiempo (−0,3) + currículum | 98% | 0,58 ± 0,30 | 25,6 ± 1,7 |
| colaborativo | A\* reactivo | 97% | 1,45 ± 0,90 | 17,2 ± 1,8 |
| colaborativo | A\* plan fijo | 62% | 47,71 ± 11,95 | 32,6 ± 4,3 |
| show_luces (no visto) | MAPPO + mapa (etapa 1) | 79% | 1,41 ± 0,64 | 41,6 ± 2,6 |
| show_luces | + tiempo (−0,3) | 89% | 1,00 ± 0,25 | 33,8 ± 2,4 |
| show_luces | + tiempo (−0,5) | 90% | 1,84 ± 0,68 | 30,1 ± 2,5 |
| show_luces | + tiempo (−1,0) | 84% | 4,89 ± 1,73 | 28,7 ± 3,1 |
| show_luces | + comunicación + tiempo (−0,3) | 80% | 1,64 ± 0,60 | 36,1 ± 2,7 |
| show_luces | + com. + tiempo, 3M pasos | 92% | 1,32 ± 0,75 | 38,0 ± 2,0 |
| show_luces | + currículum | 54% | 1,03 ± 0,23 | 53,4 ± 1,6 |
| show_luces | + tiempo (−0,3) + currículum | 90% | 1,13 ± 0,22 | 44,4 ± 1,9 |
| show_luces | A\* reactivo | 99% | 2,19 ± 0,36 | 19,2 ± 1,1 |
| show_luces | A\* plan fijo | 46% | 48,31 ± 9,54 | 40,3 ± 4,3 |
| no_visto_enjambre | MAPPO + mapa (etapa 1) | 83% | 1,27 ± 0,40 | 41,0 ± 3,5 |
| no_visto_enjambre | + tiempo (−0,3) | 83% | 1,29 ± 0,55 | 33,7 ± 3,8 |
| no_visto_enjambre | + tiempo (−1,0) | 93% | 2,47 ± 1,13 | 22,4 ± 3,0 |
| no_visto_enjambre | + comunicación + tiempo (−0,3) | 90% | 1,19 ± 0,58 | 32,5 ± 3,5 |
| no_visto_enjambre | + com. + tiempo, 3M pasos | 89% | 0,87 ± 0,34 | 30,8 ± 3,2 |
| no_visto_enjambre | + currículum | 73% | 1,89 ± 0,62 | 51,7 ± 3,2 |
| no_visto_enjambre | A\* reactivo | 99% | 2,04 ± 1,28 | 17,0 ± 1,9 |
| no_visto_enjambre | A\* plan fijo | 28% | 63,12 ± 9,08 | 54,2 ± 5,0 |

Tabla completa (incluidas las variantes −0,5 en los escenarios que faltan) en `results/mejoras/resumen.csv`; pruebas en `results/mejoras/pruebas.csv`.

![Mejoras del enjambre](results/figures/mejoras_enjambre.png)

### 7.3 H2 en el enjambre → **ahora empata con A\* reactivo en el escenario de entrenamiento y con 8 drones, pero no lo supera**

La recompensa por tiempo es la palanca principal: el tiempo baja de 36,0 a 25,0 (−0,3), 20,8 (−0,5) y 17,0 pasos (−1,0), todas con p < 0,001 frente a MAPPO + mapa. Con −1,0:

| Escenario | MAPPO + mapa + tiempo (−1,0) | A\* reactivo | p | A\* plan fijo | Cambio | p |
|---|---|---|---|---|---|---|
| colaborativo | 17,0 | 17,2 | 0,83 (n.s.) | 32,6 | −48% | < 0,001 |
| escala_8 (no visto) | 28,8 | 28,2 | 0,72 (n.s.) | 80,1 | −64% | < 0,001 |
| escala_16 (no visto) | 39,9 | 35,7 | 0,056 (n.s.) | 108,6 | −63% | < 0,001 |
| no_visto_enjambre | 22,4 | 17,0 | < 0,001 (A\* más rápido) | 54,2 | −59% | < 0,001 |
| show_luces (no visto) | 28,7 | 19,2 | < 0,001 (A\* más rápido) | 40,3 | −29% | < 0,001 |

Tres semillas de entrenamiento con −1,0 en 'colaborativo': 17,0, 17,3 y 17,2 pasos (media 17,2 ± 0,2), con 97% a 99% de éxito. La brecha con A\* reactivo pasó de 2,1 veces a cero en 'colaborativo', sin perder la ventaja en colisiones (0,74 contra 1,45, −49%, p = 0,14, no significativo). Frente a A\* con plan fijo, el enjambre DRL ahora es más rápido en los cinco escenarios (−29% a −64%).

Lo que no se logró: ser **más rápido** que A\* reactivo. Es una cota difícil, porque A\* reactivo conoce en cada paso la posición exacta de todos los drones y obstáculos y sigue caminos mínimos. Además hay un compromiso: con −1,0 el show de luces tiene más choques que A\* reactivo (4,89 contra 2,19, p = 0,003). La variante −0,3 es la más equilibrada en seguridad (−54% de colisiones frente a A\* reactivo en el show, p < 0,001) y −1,0 la más rápida.

**Comunicación.** Sola empeora (colaborativo 95% → 87%, show 70%). Con recompensa por tiempo, en la ablación con 3 semillas no aporta: éxito 97% contra 99% en colaborativo (n.s.), 86% contra 91% en el show (McNemar p = 0,049, a favor de no comunicar) y 89% contra 86% en el enjambre no visto (n.s.). Un mensaje con la próxima celda planeada no agrega información útil cuando los drones ya ven a sus vecinos en la ventana local.

**Más entrenamiento.** Con 3M pasos (comunicación + tiempo −0,3) el tiempo no baja (26,1 contra 25,0 pasos), pero las colisiones sí: es la variante más segura al escalar (ver 7.5).

### 7.4 H4: show de luces por encima del 80% → **se cumple; H4 queda en 5 de 5**

| Modelo (entrenado en 'colaborativo') | show_luces (semillas 0 / 1 / 2) | no_visto_enjambre (semillas 0 / 1 / 2) |
|---|---|---|
| MAPPO + mapa (etapa 1) | 79% / 81% / 79% (media 79,7%) | 83% / 78% / 81% (media 80,7%) |
| + tiempo (−0,3) | **89% / 91% / 94% (media 91,3%)** | **83% / 84% / 90% (media 85,7%)** |
| + tiempo (−1,0) | 84% / 95% / 96% (media 91,7%) | 93% / 92% / 88% (media 91,0%) |

El aumento del show (79% → 89%, semilla 0) es significativo en las tres semillas juntas (300 pares, McNemar p < 0,001). Los fallos del show eran sobre todo por llegar al límite de 60 pasos: al apurar la misión, los drones llegan antes.

**Currículum.** Por sí solo no ayudó: el show bajó a 54% y el enjambre no visto a 73%. Entrenar con 2 a 6 drones y escenarios variados diluye la presión por terminar rápido en el escenario de 4 drones. Combinado con la recompensa por tiempo llega a 90% en el show, igual que sin currículum, pero con misiones más largas (44,4 contra 33,8 pasos). Con este presupuesto, el currículum no aporta frente a la recompensa por tiempo.

Con esto, los cinco escenarios no vistos superan el 80%: rápido 100%, grande 100%, muros 100% (PPO + mapa), enjambre no visto 83–93% y show 84–94% (MAPPO + mapa + tiempo).

### 7.5 Escalado a 8 y 16 drones (sin reentrenar)

Los modelos entrenados con 4 drones se aplican tal cual a 8 drones en una grilla de 16×16 (`escala_8`) y a 16 drones en una de 20×20 (`escala_16`).

| Drones | Método | Éxito | Colisiones | Tiempo |
|---|---|---|---|---|
| 8 | MAPPO + mapa (etapa 1) | 95% | 2,29 | 52,7 |
| 8 | + tiempo (−1,0) | 96% | 5,20 | 28,8 |
| 8 | + com. + tiempo, 3M pasos | 97% | 1,29 | 40,8 |
| 8 | A\* reactivo | 96% | 5,64 | 28,2 |
| 8 | A\* plan fijo | 15% | 228,6 | 80,1 |
| 16 | MAPPO + mapa (etapa 1) | 86% | 6,88 | 73,5 |
| 16 | + tiempo (−1,0) | 97% | 11,15 | 39,9 |
| 16 | + com. + tiempo, 3M pasos | 97% | 4,46 | 55,8 |
| 16 | A\* reactivo | 97% | 10,64 | 35,7 |
| 16 | A\* plan fijo | 2% | 749,0 | 108,6 |

- El éxito se mantiene entre 92% y 97% con 16 drones; el plan fijo colapsa (2%).
- Las colisiones crecen con la densidad para todos los métodos. El modelo con 3M pasos tiene 58% menos colisiones que A\* reactivo con 16 drones (4,46 contra 10,64, p < 0,001) y 77% menos con 8 (p < 0,001), con el mismo éxito, pero tarda más (+45% a +56%).
- La variante −1,0 iguala a A\* reactivo en éxito, colisiones y tiempo con 8 drones (diferencias no significativas).

![Escalado](results/figures/escalado_enjambre.png)

### 7.6 Validación en física 3D (PyBullet)

`swarm/fisica3d.py` vuela los mismos episodios en 3D: celdas de 2 m, columnas de 5 a 10 m de alto, obstáculos móviles esféricos que se desplazan de forma continua, drones como cuerpos rígidos de 1 kg que despegan del suelo y vuelan a 3 m con un controlador PD (aceleración máxima 6 m/s², velocidad máxima 3 m/s, arrastre), ráfagas de viento de Ornstein-Uhlenbeck (σ = 0, 1,5 y 3 m/s² de aceleración equivalente) y colisiones medidas con contactos físicos. Las políticas deciden cada 1,2 s sobre la grilla, como planificador de alto nivel. Es un modelo de punto masa con empuje limitado, no un cuadricóptero con hélices.

| Escenario, viento | Método | Éxito | Colisiones físicas | Tiempo (s) |
|---|---|---|---|---|
| dinamico, 0 | PPO + mapa | 100% | 0,29 | 14,3 |
| dinamico, 0 | A\* reactivo | 100% | 0,35 | 12,7 |
| dinamico, 3,0 | PPO + mapa | 100% | 1,26 | 18,7 |
| dinamico, 3,0 | A\* reactivo | 100% | 1,13 | 17,0 |
| colaborativo, 0 | MAPPO + mapa + tiempo (−1,0) | 99% | 0,67 | 19,9 |
| colaborativo, 0 | A\* reactivo | 99% | 1,13 | 20,2 |
| colaborativo, 0 | A\* plan fijo | 97% | 2,77 | 21,7 |
| colaborativo, 1,5 | MAPPO + mapa + tiempo (−1,0) | 99% | 0,68 | 20,1 |
| colaborativo, 1,5 | A\* reactivo | 100% | 1,17 | 19,5 |
| colaborativo, 3,0 | MAPPO + mapa + tiempo (−1,0) | 96% | 5,43 | 30,7 |
| colaborativo, 3,0 | A\* reactivo | 100% | 4,29 | 25,4 |
| show_luces, 0 | MAPPO + mapa + tiempo (−0,3) | 93% | 1,07 | 39,8 |
| show_luces, 0 | MAPPO + mapa + tiempo (−1,0) | 100% | 1,96 | 25,2 |
| show_luces, 0 | A\* reactivo | 99% | 2,40 | 22,0 |
| show_luces, 0 | A\* plan fijo | 100% | 3,70 | 20,7 |

Los obstáculos móviles se mueven sin mirar las órdenes de vuelo de los drones; los choques con ellos los resuelve PyBullet (versión corregida tras la revisión del PR 2, que sube las colisiones con obstáculos móviles de todos los métodos). Tabla completa en `results/fisica3d/resumen.csv` y pruebas en `results/fisica3d/pruebas.csv`.

- **Lo aprendido en la grilla sobrevive a la inercia y al viento moderado.** Sin viento y con σ = 1,5, el enjambre DRL con −1,0 empata con A\* reactivo en tiempo (19,9 contra 20,2 s, p = 0,78) y en éxito, con 41% menos colisiones (0,67 contra 1,13, p = 0,005). Con −0,3 tiene 55% menos colisiones que A\* reactivo en el show (1,07 contra 2,40, p < 0,001).
- **Con viento fuerte (σ = 3) el DRL se degrada más que A\*:** más colisiones (5,43 contra 4,29 en colaborativo, p = 0,011) y algo menos de éxito (96% contra 100%). El modelo de la etapa 1, prudente y lento, es el que más sufre (68% de éxito), porque pasa más tiempo expuesto al viento.
- **En física, el plan fijo funciona mucho mejor que en la grilla** (97% a 100% de éxito, 1 a 4 colisiones por episodio en vez de 48 a 63). En la grilla, un dron con plan fijo bloqueado por otro "choca" en cada paso que insiste; en física, los drones se empujan y siguen. Las colisiones del plan fijo en la grilla exageran su desventaja: en física, el DRL igual tiene entre 42% y 80% menos colisiones que el plan fijo sin viento o con viento moderado (32% para PPO sin mapa con σ = 1,5, n.s.), pero no es más rápido (salvo −1,0 en colaborativo, −8%, n.s.).
- Energía (integral de la fuerza de control): sin viento fuerte, con −1,0 es similar a A\* reactivo (−2% a +18%); el modelo de la etapa 1 gasta el doble porque flota más tiempo.

![Física 3D](results/figures/fisica3d.png)

### 7.7 Ablación con 3 semillas

Cada componente se compara con el mismo modelo entrenado sin él (semillas 0, 1, 2; 300 pares). Éxito medio (completo → sin el componente):

| Componente | Escenario | Con | Sin | McNemar p | Otros efectos |
|---|---|---|---|---|---|
| Pista del mapa (1 dron) | no_visto_muros | 100% | 68,3% | < 0,001 | tiempo 16,0 vs 47,6 pasos |
| Pista del mapa (1 dron) | no_visto_grande | 100% | 87,3% | < 0,001 | colisiones 0,42 vs 6,90 |
| Pista del mapa (enjambre) | colaborativo | 94,7% | 82,0% | < 0,001 | |
| Pista del mapa (enjambre) | show_luces | 79,7% | 53,7% | < 0,001 | |
| Pista del mapa (enjambre) | no_visto_enjambre | 80,7% | 70,3% | 0,001 | |
| Crítico centralizado (vs IPPO) | colaborativo | 94,7% | 95,3% | 0,85 | sin diferencia |
| Crítico centralizado | show_luces | 79,7% | 71,3% | 0,021 | ayuda a transferir |
| Crítico centralizado | no_visto_enjambre | 80,7% | 77,3% | 0,30 | |
| Memoria de visitas (1 dron, con mapa) | los 4 escenarios | 99–100% | 99–100% | ≥ 0,63 | no aporta con mapa |
| Memoria de visitas (enjambre) | colaborativo | 94,7% | 88,0% | 0,001 | |
| Memoria de visitas (enjambre) | show_luces | 79,7% | 47,3% | < 0,001 | |
| Memoria de visitas (enjambre) | no_visto_enjambre | 80,7% | 65,3% | < 0,001 | |
| Filtro de Kalman (PPO + mapa) | GPS ruidoso | 99,7% | 97,7% | 0,070 | colisiones 0,53 vs 0,87 (p < 0,001), tiempo 14,7 vs 18,8 (p < 0,001) |
| Recompensa por tiempo (−0,3) | colaborativo / show / no visto | 98,7 / 91,3 / 85,7% | 94,7 / 79,7 / 80,7% | 0,008 / < 0,001 / 0,08 | tiempo −22% a −27% |
| Recompensa por tiempo (−1,0) | colaborativo / show / no visto | 98,0 / 91,7 / 91,0% | 94,7 / 79,7 / 80,7% | 0,041 / < 0,001 / < 0,001 | tiempo −41% a −50%; más colisiones en show y no visto |
| Comunicación (con tiempo −0,3) | colaborativo / show / no visto | 97,0 / 86,3 / 88,7% | 98,7 / 91,3 / 85,7% | 0,23 / 0,049 / 0,26 | no aporta |

Lo que más aporta: la pista del mapa (sobre todo para generalizar), la memoria de celdas visitadas en el enjambre (en el show, sin memoria el éxito cae de 80% a 47%), la recompensa por tiempo y, con GPS ruidoso, el filtro de Kalman. El crítico centralizado solo ayuda a transferir al show (+8 puntos, p = 0,021) y la comunicación de intenciones no aporta. La memoria de visitas, que en la etapa 1 había mejorado la generalización de un dron sin mapa, ya no aporta con la pista del mapa (ese resultado se midió con una versión anterior del simulador).

![Ablación](results/figures/ablacion.png)

### 7.8 Videos

`results/videos/` tiene cuatro clips en MP4 (para las slides) y GIF: el mismo episodio de 'colaborativo' con MAPPO + mapa + tiempo y con A\* reactivo lado a lado, el show de luces, 16 drones y un vuelo en la capa física 3D con viento.

### 7.9 Estado de las hipótesis tras la segunda etapa

| Hipótesis | Etapa 1 | Etapa 2 |
|---|---|---|
| H1 (colisiones −30%) | Se cumple vs plan fijo y vs A\* reactivo con ruido o en el show | Se mantiene; con 8 y 16 drones, −58% a −77% vs A\* reactivo (modelo de 3M pasos). En física 3D, −42% a −80% vs plan fijo sin viento fuerte y −41% vs A\* reactivo en colaborativo |
| H2 (menor tiempo) | Parcial: solo un dron con mapa | Parcial, más amplia: el enjambre DRL es más rápido que el plan fijo en los 5 escenarios (−29% a −64%) y empata con A\* reactivo en colaborativo, 8 drones y física 3D; no lo supera |
| H3 (Kalman) | Se cumple | Se confirma con 3 semillas para PPO + mapa |
| H4 (> 80% no vistos) | 4 de 5 | **5 de 5** (show 89–94%, media 91% en 3 semillas) |
