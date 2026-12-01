import numpy as np
from tqdm import tqdm
import torch
import random
import os
from utils import (
    build_args,
    create_optimizer,
    load_missing_graph_dataset,
)
from utils import cluster_probing_full_batch, tsne_visualization
from models import build_model


def train(model, graph_adj, graph_similarity, feat, missing_index, optimizer, max_epoch, device, num_classes, args):
    graph_adj = graph_adj.to(device)
    graph_similarity = graph_similarity.to(device)
    x = feat.to(device)
    epoch_iter = tqdm(range(max_epoch))

    # 构建日志文件名
    # log_filename = f"log_{args.dataset}_{args.missing_rate}.txt"

    for epoch in epoch_iter:
        model.train()

        # 适配新的三元组返回值: loss_D, loss_E, loss_fp
        loss_D, loss_E, loss_fp = model(graph_adj, graph_similarity, x, missing_index, num_classes)

        # 融合总损失（fp_prior_weight 已在模型内部乘过，此处直接加即可）
        loss = args.D_para * loss_D + args.E_para * loss_E + loss_fp

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_iter.set_description(f"# Epoch {epoch}: train_loss: {loss.item():.4f}")

        if epoch % 10 == 0:
            # 记录详细的 loss 信息到 txt 文件
            # with open(log_filename, "a") as f:
            #     f.write(f"Epoch {epoch}: loss_D = {args.D_para * loss_D.item():.4f}, "
            #             f"loss_E = {args.E_para * loss_E.item():.4f}, "
            #             f"loss_fp = {loss_fp.item():.4f}, "
            #             f"loss = {loss.item():.4f}\n")

            result_str = cluster_probing_full_batch(model, graph_adj, x, device)
            # with open(log_filename, "a") as f:
            #     f.write(result_str + "\n")

    # 最终结果写入 txt
    result_str = cluster_probing_full_batch(model, graph_adj, x, device)
    # with open(log_filename, "a") as f:
    #     f.write("Final Results:\n")
    #     f.write(result_str + "\n")
    print("Final Results:")
    print(result_str)

    # ========== Auto-generate t-SNE visualization after training ==========
    os.makedirs("tsne_plots", exist_ok=True)
    model.eval()
    with torch.no_grad():
        embeddings = model.embed(graph_adj.to(device), feat.to(device))
        labels = graph_adj.ndata["label"].cpu().numpy()
        save_name = f"{args.dataset}_missing_{args.missing_rate}_tsne.png"
        save_path = os.path.join("tsne_plots", save_name)
        tsne_visualization(embeddings.cpu(), labels, save_path,
                           title=f"{args.dataset} (missing rate {args.missing_rate}) - t-SNE of Embeddings")
    # =======================================================================
    return model


def main(args):
    device = f"{args.device}"
    dataset_name = args.dataset
    max_epoch = args.max_epoch
    optim_type = args.optimizer
    lr = args.lr
    weight_decay = args.weight_decay
    missing_rate = args.missing_rate

    graph_adj, graph_similarity, missing_index, (num_features, num_classes) = load_missing_graph_dataset(dataset_name,
                                                                                                         missing_rate)
    args.num_features = num_features
    args.num_nodes = graph_adj.ndata["feat"].size(0)

    model = build_model(args)
    model.to(device)
    optimizer = create_optimizer(optim_type, model, lr, weight_decay)

    x = graph_adj.ndata["feat"]
    labels = graph_adj.ndata["label"]

    train(model, graph_adj, graph_similarity, x, missing_index, optimizer, max_epoch, device, num_classes, args)


if __name__ == "__main__":
    args = build_args()
    print(f'{args.missing_rate} {args.dataset}')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(args)
    main(args)
