if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

export CUDA_VISIBLE_DEVICES=0,1,2

seq_len=1
# model_name=Transformer
root_path="./dataset/"
gpu=2
epoch=15
patience=10

for model_name in MLPTent
do
for seq_len in 1
do
for pred_len in 1
do
for batch_size in 20 512
do
for d_linear1 in 2048 3072 4096
do
for d_linear2 in 2048 3072 4096
do
 python -u run_tent.py \
   --is_training 1 \
   --root_path $root_path \
   --data_path "Sensitive Content Dataset/non_sequential_train_val_batches" \
   --model $model_name \
   --data Sensitive \
   --seq_len $seq_len \
   --pred_len $pred_len \
   --enc_in 5760 \
   --dec_in 5760 \
   --c_out 2 \
   --d_linear1 $d_linear1 \
   --d_linear2 $d_linear2 \
   --featuresTo 'M' \
   --train_epochs $epoch \
   --output_default_path "./resutls" \
   --output_folder_name "SensitiveContentInVideoBCETent0005" \
   --gpu $gpu \
   --patience $patience \
   --itr 1 --batch_size $batch_size  --learning_rate 0.005 --individual #>logs/LongForecasting/$model_name'_I_'FLUX197_$seq_len'_'$pred_len.log 

done
done
done
done
done
done