#!/usr/bin/env bash
# Reentrena todos los modelos y regenera todos los resultados (~4 h en 4 núcleos de CPU).
# Si algún entrenamiento falla, el script se detiene antes de evaluar, para no mezclar
# modelos nuevos con modelos viejos.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs

run_batch() {
  # Cada argumento: "nombre_del_log|comando"
  local pids=() names=() failed=0
  for job in "$@"; do
    local name="${job%%|*}" cmd="${job#*|}"
    bash -c "$cmd" > "runs/$name.log" 2>&1 &
    pids+=($!)
    names+=("$name")
  done
  for k in "${!pids[@]}"; do
    if ! wait "${pids[$k]}"; then
      echo "ERROR: falló el entrenamiento ${names[$k]} (ver runs/${names[$k]}.log)" >&2
      failed=1
    fi
  done
  if [ "$failed" -ne 0 ]; then
    echo "Se cancela la evaluación: hay entrenamientos fallidos." >&2
    exit 1
  fi
}

run_batch \
  "ppo_dinamico_s0|python train.py --scenario dinamico" \
  "ppo_estatico_s0|python train.py --scenario estatico" \
  "ppo_ruido_gps_s0|python train.py --scenario ruido_gps" \
  "ppo_ruido_kalman_s0|python train.py --scenario ruido_kalman"
run_batch \
  "ppo_dinamico_s1|python train.py --scenario dinamico --seed 1" \
  "ppo_dinamico_s2|python train.py --scenario dinamico --seed 2" \
  "mappo_colaborativo_s0|python train_mappo.py --scenario colaborativo" \
  "ippo_colaborativo_s0|python train_mappo.py --scenario colaborativo --critic local"
run_batch \
  "mappo_show_luces_s0|python train_mappo.py --scenario show_luces" \
  "mappo_colaborativo_s1|python train_mappo.py --scenario colaborativo --seed 1" \
  "mappo_colaborativo_s2|python train_mappo.py --scenario colaborativo --seed 2"
# Variante "+ mapa": la observación agrega la pista global del mapa estático (ver swarm/core.py)
run_batch \
  "ppo_mapa_dinamico_s0|python train.py --mapa --scenario dinamico" \
  "ppo_mapa_dinamico_s1|python train.py --mapa --scenario dinamico --seed 1" \
  "ppo_mapa_dinamico_s2|python train.py --mapa --scenario dinamico --seed 2" \
  "ppo_mapa_ruido_gps_s0|python train.py --mapa --scenario ruido_gps"
run_batch \
  "mappo_mapa_colaborativo_s0|python train_mappo.py --mapa --scenario colaborativo" \
  "mappo_mapa_show_luces_s0|python train_mappo.py --mapa --scenario show_luces" \
  "mappo_mapa_colaborativo_s1|python train_mappo.py --mapa --scenario colaborativo --seed 1" \
  "ppo_mapa_ruido_kalman_s0|python train.py --mapa --scenario ruido_kalman"
run_batch \
  "mappo_mapa_colaborativo_s2|python train_mappo.py --mapa --scenario colaborativo --seed 2" \
  "ippo_colaborativo_s1|python train_mappo.py --scenario colaborativo --critic local --seed 1" \
  "ippo_colaborativo_s2|python train_mappo.py --scenario colaborativo --critic local --seed 2"

# Segunda etapa: recompensa por tiempo, comunicación, currículum y ablaciones (ver RESULTADOS.md, sección 7)
run_batch \
  "mappo_mapa_tiempo_colaborativo_s0|python train_mappo.py --mapa --paso -0.3" \
  "mappo_mapa_tiempo_colaborativo_s1|python train_mappo.py --mapa --paso -0.3 --seed 1" \
  "mappo_mapa_tiempo_colaborativo_s2|python train_mappo.py --mapa --paso -0.3 --seed 2" \
  "mappo_mapa_tiempo05_colaborativo_s0|python train_mappo.py --mapa --paso -0.5 --name mappo_mapa_tiempo05_colaborativo_s0"
run_batch \
  "mappo_mapa_tiempo10_colaborativo_s0|python train_mappo.py --mapa --paso -1.0 --name mappo_mapa_tiempo10_colaborativo_s0" \
  "mappo_mapa_tiempo10_colaborativo_s1|python train_mappo.py --mapa --paso -1.0 --seed 1 --name mappo_mapa_tiempo10_colaborativo_s1" \
  "mappo_mapa_tiempo10_colaborativo_s2|python train_mappo.py --mapa --paso -1.0 --seed 2 --name mappo_mapa_tiempo10_colaborativo_s2" \
  "mappo_mapa_com_colaborativo_s0|python train_mappo.py --mapa --comm"
run_batch \
  "mappo_mapa_com_tiempo_colaborativo_s0|python train_mappo.py --mapa --comm --paso -0.3" \
  "mappo_mapa_com_tiempo_colaborativo_s1|python train_mappo.py --mapa --comm --paso -0.3 --seed 1" \
  "mappo_mapa_com_tiempo_colaborativo_s2|python train_mappo.py --mapa --comm --paso -0.3 --seed 2" \
  "mappo_mapa_com_tiempo_largo_s0|python train_mappo.py --mapa --comm --paso -0.3 --steps 3000000 --name mappo_mapa_com_tiempo_largo_s0"
run_batch \
  "mappo_mapa_curriculum_s0|python train_mappo.py --mapa --curriculum" \
  "mappo_mapa_tiempo_curriculum_s0|python train_mappo.py --mapa --curriculum --paso -0.3 --name mappo_mapa_tiempo_curriculum_s0" \
  "ippo_mapa_colaborativo_s0|python train_mappo.py --mapa --critic local" \
  "ippo_mapa_colaborativo_s1|python train_mappo.py --mapa --critic local --seed 1"
run_batch \
  "ippo_mapa_colaborativo_s2|python train_mappo.py --mapa --critic local --seed 2" \
  "mappo_mapa_sinmem_colaborativo_s0|python train_mappo.py --mapa --sin-memoria" \
  "mappo_mapa_sinmem_colaborativo_s1|python train_mappo.py --mapa --sin-memoria --seed 1" \
  "mappo_mapa_sinmem_colaborativo_s2|python train_mappo.py --mapa --sin-memoria --seed 2"
run_batch \
  "ppo_mapa_sinmem_dinamico_s0|python train.py --mapa --sin-memoria --scenario dinamico" \
  "ppo_mapa_sinmem_dinamico_s1|python train.py --mapa --sin-memoria --scenario dinamico --seed 1" \
  "ppo_mapa_sinmem_dinamico_s2|python train.py --mapa --sin-memoria --scenario dinamico --seed 2" \
  "ppo_mapa_ruido_gps_s1|python train.py --mapa --scenario ruido_gps --seed 1"
run_batch \
  "ppo_mapa_ruido_gps_s2|python train.py --mapa --scenario ruido_gps --seed 2" \
  "ppo_mapa_ruido_kalman_s1|python train.py --mapa --scenario ruido_kalman --seed 1" \
  "ppo_mapa_ruido_kalman_s2|python train.py --mapa --scenario ruido_kalman --seed 2"

python evaluate.py
python evaluate_seeds.py
python evaluate_mejoras.py --jobs 4
python evaluate_3d.py --jobs 4
python ablacion.py --jobs 4
python figuras_mejoras.py
python videos.py
python export_episodes.py --episodes 5
python export_policies.py
