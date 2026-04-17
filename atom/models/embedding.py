



import torch

from collections import defaultdict
from atom.utils.common import merge


class EmbeddingBase(torch.nn.Module):


    def __init__(self, all_features, feature_defs, device, **kw):
        super(EmbeddingBase, self).__init__()
        self.device = device
        self.input_groups = defaultdict(int)
        self.dense_index :Dict[str, List[int]] = {}
        self.sparse_feat: Dict[str, List[int]] = {}
        self.sparse_group: Dict[str, List[int]] = {}
        self.feat_embeddings = dict()
        for feat_name in all_features:
            feat = feature_defs[feat_name]
            for group in feat.group:
                self.input_groups[group] += feat.dimension
                if feat.is_sparse:
                    self.sparse_group[feat_name] = feat.group
                    self.sparse_feat[feat_name] = feat.get_params()
                    self.feat_embeddings[feat_name] = feat.embedding
                else:
                    if group not in self.dense_index:
                        self.dense_index[group] = []
                    self.dense_index[group].append(
                        [feat.start_idx, feat.end_idx])

        for name in self.dense_index:
            self.dense_index[name] = merge(self.dense_index[name])
    
    def get_dense_feat(self, batch):
        dim = batch.dim()
        dense_group_feat: Dict[str, List[torch.Tensor]] = {}
        for group in self.dense_index:
            if group not in dense_group_feat:
                dense_group_feat[group] = []
            if batch.dim() == 3:
                dense_group_feat[group] += [
                    batch[:, :, x[0]:x[1]] for x in self.dense_index[group]]
            elif batch.dim() == 2:
                dense_group_feat[group] += [
                    batch[:, x[0]:x[1]] for x in self.dense_index[group]]
            else:
                raise RuntimeError('only dim=2/3 tensor were support now')
        return dense_group_feat

















































































class CompactEmbedding(EmbeddingBase):






    def __init__(self, all_features, feature_defs, device, **kw):
        super(CompactEmbedding, self).__init__(all_features, feature_defs, device, **kw)






        self.offset = dict()
        self.sparse_index = dict()
        self.sparse_group_info = dict()
        for name in self.sparse_feat:
            feat = self.sparse_feat[name]

            for group in self.sparse_group[name]:
                if group not in self.sparse_group_info:
                    self.sparse_group_info[group] = []
                self.sparse_group_info[group].append(feat)

        self.embedding_dict = torch.nn.ModuleDict()
        for group in self.sparse_group_info:
            dim_diff, num_embeddings, embedding_dim, offsets = 0, 0, 0, []
            for feat in self.sparse_group_info[group]:
                if feat[0] == 1:
                    raise NotImplementedError(f"varlen sparse feature is not "
                        f"supoort now(feature group:{group}, since we do not "
                        f"have a real situation to test this kind of feature "
                        f"now, put your implement here if you have the idea")
                offsets += [num_embeddings for _ in range(feat[1], feat[2])]
                if group not in self.sparse_index:
                    self.sparse_index[group] = []
                self.sparse_index[group] += [i for i in range(feat[1], feat[2])]
                num_embeddings += feat[3]
                embedding_dim = max(embedding_dim, feat[4])
            self.offsets[group] = torch.IntTensor(offests).to(self.device)
            self.embedding_dict[group] = torch.nn.Embedding(
                num_embeddings, embedding_dim)
            
            for feat in self.sparse_group_info[group]:
                dim_diff += embedding_dim - feat[4]
            if group not in self.input_groups:
                self.input_groups[group] = 0
            self.input_groups[group] += dim_diff


    def forward(self, batch):
        group_feat = self.get_dense_feat(batch)
        group_merge: Dict[str, torch.Tensor] = {}
        for group, emb_layer in self.embedding_dict.items():
            if batch.dim() == 3:
                emb = batch[:, :, self.sparse_index[group]].int() + self.offsets[group]
                emb = emb_layer(emb.int())
                emb = emb.reshape(emb.shape[0], emb.shape[1], -1)
            elif batch.dim() == 2:
                emb = batch[:, self.sparse_index[group]].int() + self.offsets[group]
                emb = emb_layer(emb.int())
                emb = emb.reshape(emb.shape[0], -1)
            else:
                raise RuntimeError('only dim=2/3 tensor were support now')
            if group not in group_feat:
                group_feat[group] = []
            group_feat[group].append(emb)
        for group in group_feat:
            group_merge[group] = torch.cat(group_feat[group], dim = -1)
        return group_merge



