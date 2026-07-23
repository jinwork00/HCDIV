from data_provider.data_loader import Dataset_SC, Dataset_Pred
from torch.utils.data import DataLoader
import torch

data_dict = {
    'Sensitive': Dataset_SC,
}

def data_provider(args, flag):
    print(">> dataset_instance create...")
    global dataset_instance

    timeenc = 0 if args.embed != 'timeF' else 1

    Data = data_dict[args.data]
    if 'dataset_instance' not in globals():
        dataset_instance = Dataset_SC(
            root_path=args.root_path,
            data_path=args.data_path,
            featuresTo=args.featuresTo,
            target=args.target,
            csv_path="./dataset/dataset_index.csv"
        )

    total_size = len(dataset_instance)
    train_size = int(total_size * 0.8)
    val_size = int(total_size * 0.1)
    test_size = total_size - train_size - val_size

    if flag == 'train':
        labels, features = dataset_instance.get_subset(0, train_size)
    elif flag == 'val':
        labels, features = dataset_instance.get_subset(train_size, train_size + val_size)
    elif flag == 'test':
        labels, features = dataset_instance.get_subset(train_size + val_size, total_size)

    subset_dataset = torch.utils.data.TensorDataset(torch.tensor(features), torch.tensor(labels))

    print(flag, len(subset_dataset))

    data_loader = DataLoader(
        subset_dataset,
        batch_size=args.batch_size,
        shuffle=(flag != 'test'),
        num_workers=args.num_workers,
        drop_last=True
    )

    return data_loader

    # if flag == 'test':
    #     shuffle_flag = False
    #     drop_last = True
    #     batch_size = args.batch_size

    # elif flag == 'pred':
    #     shuffle_flag = False
    #     drop_last = False
    #     batch_size = 1
    #     Data = Dataset_Pred

    # else:
    #     shuffle_flag = True
    #     drop_last = True
    #     batch_size = args.batch_size

    # data_set = Data(
    #     root_path=args.root_path,
    #     data_path=args.data_path,
    #     flag=flag,
    #     featuresTo=args.featuresTo,
    #     target=args.target,
    # )
    # print(flag, len(data_set))
    # data_loader = DataLoader(
    #     data_set,
    #     batch_size=batch_size,
    #     shuffle=shuffle_flag,
    #     num_workers=args.num_workers,
    #     drop_last=drop_last)
        
    # return data_loader