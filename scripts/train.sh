if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

log_dir="MLP_rank"

if [ ! -d "./logs/"$log_dir ]; then
    mkdir "./logs/"$log_dir
fi

export CUDA_VISIBLE_DEVICES=""

seq_len=1
model_name=Transformer
root_path="./dataset/"
gpu=0
epoch=100
patience=20

export CUDA_VISIBLE_DEVICES=0

# parentdir은 22개의 c_out
# 연령별은 4개

for model_name in MLPCE MLPFL MLPGFL
do
for seq_len in 1
do
for pred_len in 1
do
for batch_size in 512
do
for d_linear1 in 3072 4096
do
for d_linear2 in 2048 3072
do
for learning_rate in 0.005 0.0005 0.00005 0.000005
do
    lr_suffix=$(echo "$learning_rate" | awk -F'.' '{print $2}')
    output_folder_name="SensitiveContentInVideo_rank5_"$model_name"_"$lr_suffix

    python -u run.py \
    --is_training 1 \
    --root_path $root_path \
    --data_path "/mnt/sdb1/jsw/Sensitive Content Dataset/non_sequential_train_val_batches/" \
    --model $model_name \
    --data Sensitive \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 5760 \
    --dec_in 5760 \
    --c_out 5 \
    --d_linear1 $d_linear1 \
    --d_linear2 $d_linear2 \
    --featuresTo 'M' \
    --train_epochs $epoch \
    --output_default_path "./resutls" \
    --output_folder_name $output_folder_name \
    --patience $patience \
    --itr 1 --batch_size $batch_size  --learning_rate $learning_rate --individual >logs/$log_dir/$model_name'_I_'$d_linear1'_'$d_linear2'_'$lr_suffix.log 
done
done
done
done
done
done
done

# for model_name in Transformer
# do
# for seq_len in 1
# do
# for pred_len in 1
# do
# for batch_size in 20 128
# do
# for d_model in 512 1024 2048 4096
# do
# for d_ff in 1024 2048 4096
# do
#  python -u run.py \
#    --is_training 1 \
#    --root_path $root_path \
#    --data_path "Sensitive Content Dataset/non_sequential_train_val_batches" \
#    --model $model_name \
#    --data Sensitive \
#    --seq_len $seq_len \
#    --pred_len $pred_len \
#    --enc_in 5760 \
#    --dec_in 5760 \
#    --d_model $d_model\
#    --d_ff $d_ff\
#    --c_out 2 \
#    --featuresTo 'M' \
#    --train_epochs $epoch \
#    --output_default_path "./resutls" \
#    --output_folder_name "SensitiveContentInVideo" \
#    --gpu $gpu \
#    --patience $patience \
#    --itr 1 --batch_size $batch_size  --learning_rate 0.05 --individual #>logs/LongForecasting/$model_name'_I_'FLUX197_$seq_len'_'$pred_len.log 

# done
# done
# done
# done
# done
# done





