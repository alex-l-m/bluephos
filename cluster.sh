#!/bin/sh
#SBATCH --account=rrg-ovoznyy
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --export=ALL
#SBATCH --time=23:59:59

# Needed for conda
source ~/.bashrc

# Set up environment
conda activate bluephos
module load CCEnv
# Orca requirements
module load StdEnv/2020 gcc/10.3.0 openmpi/4.1.1
module load orca/5.0.4

# Print ORCA path
echo "ORCA path:"
echo $EBROOTORCA/orca

# Starting the ray cluster
SLURM_CPUS_PER_TASK=40
SLURM_GPUS_PER_TASK=0
# Copying from ray docs:
# https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html#starting-the-ray-head-node

# Obtain the head IP address
# Getting the node names
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)

head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# if we detect a space character in the head node IP, we'll
# convert it to an ipv4 address. This step is optional.
if [[ "$head_node_ip" == *" "* ]]; then
IFS=' ' read -ra ADDR <<<"$head_node_ip"
if [[ ${#ADDR[0]} -gt 16 ]]; then
  head_node_ip=${ADDR[1]}
else
  head_node_ip=${ADDR[0]}
fi
echo "IPV6 address detected. We split the IPV4 address as $head_node_ip"
fi

# Starting the Ray head node
port=6379
ip_head=$head_node_ip:$port
export ip_head
echo "IP Head: $ip_head"
export RAY_ADDRESS=$ip_head

echo "Starting HEAD at $head_node"
#    ray start --head --temp-dir /scratch/o/ovoznyy/alexlm/bluephos/logs --node-ip-address="$head_node_ip" --port=$port \
#srun --nodes=1 --ntasks=1 -w "$head_node" \
srun --cpus-per-task=1 --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_node_ip" --port=$port \
    --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${SLURM_GPUS_PER_TASK}" --block &

# Starting the Ray worker nodes
# optional, though may be useful in certain versions of Ray < 1.0.
sleep 10

# number of nodes other than the head node
worker_num=$((SLURM_JOB_NUM_NODES - 1))

for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "Starting WORKER $i at $node_i"
    #srun --nodes=1 --ntasks=1 -w "$node_i" \
    srun --cpus-per-task=1 --nodes=1 --ntasks=1 -w "$node_i" \
        ray start --address "$ip_head" \
        --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${SLURM_GPUS_PER_TASK}" --block &
    sleep 5
done

sleep 10

tox -e run-pipeline -- --t_ste 1000 --ligand_smiles ./path_table.csv --feature ./bluephos/parameters/element_features.csv --train ./bluephos/parameters/train_stats.csv --weight ./bluephos/parameters/full_energy_model_weights.pt -o . --set-config optimize_geometries.num_cpus=1 --set-config optimize_geometries.batch_size=1 --set-config dft_run.num_cpus=40

rm -rf latest_logs
mv /tmp/ray/session_latest/logs latest_logs
