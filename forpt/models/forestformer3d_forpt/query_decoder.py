"""Query decoder of ForestFormer3D.

Instance queries are projected from backbone features of sampled points;
learned semantic queries (one per semantic class) are appended to them.
"""

import torch
import torch.nn as nn


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout, fix=False):
        super().__init__()
        self.fix = fix
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, sources, queries, attn_masks=None):
        outputs = []
        for i in range(len(sources)):
            attn_mask = attn_masks[i] if attn_masks is not None else None
            output, _ = self.attn(queries[i], sources[i], sources[i], attn_mask=attn_mask)
            if self.fix:
                output = self.dropout(output)
            output = output + queries[i]
            if self.fix:
                output = self.norm(output)
            outputs.append(output)
        return outputs


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = []
        for y in x:
            z, _ = self.attn(y, y, y)
            out.append(self.norm(self.dropout(z) + y))
        return out


class FFN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout, activation_fn):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU() if activation_fn == "relu" else nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return [self.norm(self.net(y) + y) for y in x]


class QueryDecoder(nn.Module):
    """Transformer decoder predicting one mask per query.

    Args:
        num_layers (int): number of decoder layers.
        num_semantic_queries (int): number of learned semantic queries.
        in_channels (int): channels of the backbone features.
        d_model (int): decoder width.
        num_heads (int): attention heads.
        hidden_dim (int): FFN hidden width.
        dropout (float): dropout rate.
        activation_fn (str): "relu" or "gelu".
        iter_pred (bool): predict masks after every layer and use them as
            attention masks for the next layer.
        attn_mask (bool): use masked cross attention.
        fix_attention (bool): apply dropout and layer norm in cross attention.
        objectness_flag (bool): predict a score per query.
    """

    def __init__(
        self,
        num_layers=6,
        num_semantic_queries=3,
        in_channels=72,
        d_model=256,
        num_heads=8,
        hidden_dim=1024,
        dropout=0.0,
        activation_fn="gelu",
        iter_pred=True,
        attn_mask=True,
        fix_attention=True,
        objectness_flag=True,
    ):
        super().__init__()
        self.objectness_flag = objectness_flag
        self.iter_pred = iter_pred
        self.attn_mask = attn_mask
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.LayerNorm(d_model), nn.ReLU()
        )
        self.query_proj = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )
        self.semantic_queries = nn.Embedding(num_semantic_queries, in_channels)
        self.cross_attn_layers = nn.ModuleList(
            [
                CrossAttentionLayer(d_model, num_heads, dropout, fix_attention)
                for _ in range(num_layers)
            ]
        )
        self.self_attn_layers = nn.ModuleList(
            [SelfAttentionLayer(d_model, num_heads, dropout) for _ in range(num_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [
                FFN(d_model, hidden_dim, dropout, activation_fn)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        if objectness_flag:
            self.out_score = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1)
            )
        self.x_mask = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )

    def _get_queries(self, queries):
        semantic_queries = self.semantic_queries.weight
        return [
            self.query_proj(torch.cat([q, semantic_queries.to(q.device)], dim=0))
            for q in queries
        ]

    def _forward_head(self, queries, mask_feats):
        pred_scores, pred_masks, attn_masks = [], [], []
        for query, mask_feat in zip(queries, mask_feats):
            norm_query = self.out_norm(query)
            pred_scores.append(
                self.out_score(norm_query) if self.objectness_flag else None
            )
            pred_mask = torch.einsum("nd,md->nm", norm_query, mask_feat)
            if self.attn_mask:
                attn_mask = pred_mask.sigmoid() < 0.5
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
                attn_masks.append(attn_mask.detach())
            pred_masks.append(pred_mask)
        return pred_scores, pred_masks, attn_masks if self.attn_mask else None

    def forward(self, x, queries):
        """Decode masks.

        Args:
            x (list[Tensor]): per-sample voxel features (V_i, in_channels).
            queries (list[Tensor]): per-sample query features (Q_i, in_channels).

        Returns:
            dict: ``masks`` (list of (Q_i + S, V_i)), ``scores`` (list of
            (Q_i + S, 1)) and, with ``iter_pred``, ``aux_outputs`` for every
            intermediate layer. The last S queries are the semantic ones.
        """
        inst_feats = [self.input_proj(y) for y in x]
        mask_feats = [self.x_mask(y) for y in x]
        queries = self._get_queries(queries)
        if not self.iter_pred:
            for i in range(len(self.cross_attn_layers)):
                queries = self.cross_attn_layers[i](inst_feats, queries)
                queries = self.self_attn_layers[i](queries)
                queries = self.ffn_layers[i](queries)
            pred_scores, pred_masks, _ = self._forward_head(queries, mask_feats)
            return dict(masks=pred_masks, scores=pred_scores)

        pred_score, pred_mask, attn_mask = self._forward_head(queries, mask_feats)
        pred_scores, pred_masks = [pred_score], [pred_mask]
        for i in range(len(self.cross_attn_layers)):
            queries = self.cross_attn_layers[i](inst_feats, queries, attn_mask)
            queries = self.self_attn_layers[i](queries)
            queries = self.ffn_layers[i](queries)
            pred_score, pred_mask, attn_mask = self._forward_head(queries, mask_feats)
            pred_scores.append(pred_score)
            pred_masks.append(pred_mask)
        aux_outputs = [
            dict(masks=masks, scores=scores)
            for scores, masks in zip(pred_scores[:-1], pred_masks[:-1])
        ]
        return dict(masks=pred_masks[-1], scores=pred_scores[-1], aux_outputs=aux_outputs)
