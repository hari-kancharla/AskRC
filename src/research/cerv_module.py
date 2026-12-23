"""CERVModule: encoder + usefulness-weighted aggregation + calibrated confidence.

Forward:
  - Encode each (q, passage, answer) triple -> h_i, u_i, v_i
  - Aggregate passages by usefulness-weighted softmax -> h_agg, v_bar
  - Combine h_agg, v_bar, reader confidence, no-answer prob, retrieval features
  - Output calibrated confidence c = sigmoid(w_c . [h_agg ; v_bar ; r ; r_none ; f_ret])
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cerv_encoder import CERVEncoder


class CERVModule(nn.Module):
    def __init__(self, model_name: str = "distilbert-base-uncased",
                 hidden: int = 768, tau_u: float = 1.0,
                 use_ranking_loss: bool = False, ranking_margin: float = 0.1,
                 device: str = "cpu"):
        super().__init__()
        self.encoder = CERVEncoder(model_name, hidden, device)
        self.tau_u = tau_u
        self.use_ranking_loss = use_ranking_loss
        self.ranking_margin = ranking_margin
        self.device = torch.device(device)
        self.hidden = hidden

        # Confidence head input dim:
        #   h_agg (hidden) + v_bar (1) + reader_conf (1) + no_answer (1) +
        #   retrieval features (5) = hidden + 8
        self.conf_input_dim = hidden + 8
        self.conf_head = nn.Linear(self.conf_input_dim, 1).to(self.device)

    def forward(self, input_ids, attention_mask, item_offsets,
                reader_confidence, reader_no_answer_prob,
                retrieval_scores, retrieval_ranks, score_margins,
                n_items: int) -> Dict:
        """
        Parameters
        ----------
        input_ids, attention_mask : flattened over all passages in batch
        item_offsets : list of length n_items+1
        reader_confidence, reader_no_answer_prob : (n_passages,)
        retrieval_scores, retrieval_ranks, score_margins : (n_passages,)
        n_items : number of questions in batch

        Returns dict with per-passage u, v, cls and per-item confidence.
        """
        u, v, cls = self.encoder(input_ids, attention_mask)
        device = u.device
        n_passages = u.shape[0]

        item_confidences = []
        item_usefulness = []
        item_support = []
        item_weights = []

        for item_idx in range(n_items):
            start = item_offsets[item_idx]
            end = item_offsets[item_idx + 1]
            if end <= start:
                item_confidences.append(torch.tensor(0.5, device=device))
                item_usefulness.append(torch.tensor(0.0, device=device))
                item_support.append(torch.tensor(0.0, device=device))
                item_weights.append(torch.tensor([], device=device))
                continue

            u_i = u[start:end]        # (k,)
            v_i = v[start:end]        # (k,)
            cls_i = cls[start:end]    # (k, hidden)

            # Usefulness-weighted softmax aggregation
            alpha = F.softmax(u_i / self.tau_u, dim=0)   # (k,)
            h_agg = (alpha.unsqueeze(-1) * cls_i).sum(dim=0)   # (hidden,)
            v_bar = (alpha * v_i).sum()                        # scalar

            # Retrieval features for this item
            rs = retrieval_scores[start:end]
            sm = score_margins[start:end]
            rc = reader_confidence[start:end]
            rn = reader_no_answer_prob[start:end]

            top1_score = rs.max() if rs.numel() > 0 else rs.new_zeros(1)
            margin = sm[0] if sm.numel() > 0 else sm.new_zeros(1)
            mean_score = rs.mean() if rs.numel() > 0 else rs.new_zeros(1)
            reader_conf_item = rc.max() if rc.numel() > 0 else rc.new_zeros(1)
            no_answer_item = rn.min() if rn.numel() > 0 else rn.new_zeros(1)

            f_ret = torch.stack([top1_score, margin, mean_score,
                                 reader_conf_item, no_answer_item])

            feat = torch.cat([
                h_agg,
                v_bar.unsqueeze(0),
                reader_conf_item.unsqueeze(0),
                no_answer_item.unsqueeze(0),
                f_ret,
            ])  # (hidden + 8,)

            c_logit = self.conf_head(feat)
            c = torch.sigmoid(c_logit)

            item_confidences.append(c.squeeze())
            item_usefulness.append(u_i.mean())
            item_support.append(v_bar)
            item_weights.append(alpha)

        confidences = torch.stack(item_confidences)  # (n_items,)

        return {
            "u": u, "v": v, "cls": cls,
            "confidence": confidences,
            "item_usefulness": torch.stack(item_usefulness),
            "item_support": torch.stack(item_support),
            "item_weights": item_weights,
        }

    def compute_loss(self, outputs: Dict, support_labels: torch.Tensor,
                     useful_labels: torch.Tensor, answer_correct: torch.Tensor,
                     lambda_support: float = 1.0, lambda_useful: float = 1.0,
                     lambda_calib: float = 1.0, lambda_qa: float = 1.0,
                     use_ranking_loss: bool = False,
                     ranking_margin: float = 0.1) -> Dict:
        """Multi-task loss:
        L = L_QA + lambda_support*L_support + lambda_useful*L_useful
            + lambda_calib*L_calib [+ lambda_rank*L_rank]

        L_support : BCE(v_i, support_labels)       per passage
        L_useful  : BCE(u_i, useful_labels)        per passage
        L_calib   : MSE(confidence, answer_correct) per item  (Brier score)
        L_QA      : 0 here (reader trained separately)
        """
        u = outputs["u"]
        v = outputs["v"]
        confidence = outputs["confidence"]

        support_loss = F.binary_cross_entropy(v, support_labels)
        useful_loss = F.binary_cross_entropy(u, useful_labels)
        calib_loss = F.mse_loss(confidence, answer_correct)
        qa_loss = confidence.new_zeros(1)

        total = (lambda_qa * qa_loss +
                 lambda_support * support_loss +
                 lambda_useful * useful_loss +
                 lambda_calib * calib_loss)

        loss_dict = {
            "loss": total,
            "qa_loss": qa_loss.item(),
            "support_loss": support_loss.item(),
            "useful_loss": useful_loss.item(),
            "calib_loss": calib_loss.item(),
        }

        if use_ranking_loss:
            pos = confidence[answer_correct > 0.5]
            neg = confidence[answer_correct < 0.5]
            if pos.numel() > 0 and neg.numel() > 0:
                rank_loss = F.margin_ranking_loss(
                    pos.unsqueeze(1).expand(-1, neg.numel()).reshape(-1),
                    neg.unsqueeze(0).expand(pos.numel(), -1).reshape(-1),
                    target=pos.new_ones(pos.numel() * neg.numel()),
                    margin=ranking_margin,
                )
                total = total + rank_loss
                loss_dict["rank_loss"] = rank_loss.item()
                loss_dict["loss"] = total

        return loss_dict

    def save(self, output_dir: str) -> None:
        import os
        os.makedirs(output_dir, exist_ok=True)
        torch.save({
            "encoder_state": self.encoder.state_dict(),
            "conf_head_state": self.conf_head.state_dict(),
            "tau_u": self.tau_u,
            "use_ranking_loss": self.use_ranking_loss,
            "ranking_margin": self.ranking_margin,
            "hidden": self.hidden,
        }, os.path.join(output_dir, "cerv.pt"))

    @classmethod
    def load(cls, output_dir: str, device: str = "cpu") -> "CERVModule":
        ckpt = torch.load(os.path.join(output_dir, "cerv.pt"),
                          map_location=device)
        obj = cls(model_name=ckpt.get("model_name", "distilbert-base-uncased"),
                  hidden=ckpt.get("hidden", 768),
                  tau_u=ckpt.get("tau_u", 1.0),
                  use_ranking_loss=ckpt.get("use_ranking_loss", False),
                  ranking_margin=ckpt.get("ranking_margin", 0.1),
                  device=device)
        obj.encoder.load_state_dict(ckpt["encoder_state"])
        obj.conf_head.load_state_dict(ckpt["conf_head_state"])
        obj.eval()
        return obj

    def predict_single(self, question: str, passages: List[str],
                       reader_outputs: List[Dict],
                       retrieval_scores: List[float],
                       retrieval_ranks: List[int],
                       score_margins: List[float],
                       tokenizer, threshold: float = 0.5,
                       max_seq_len: int = 384):
        """Run CERV on one question with its retrieved passages.

        Returns a CERVPrediction.
        """
        from .cerv_types import CERVPrediction

        self.eval()
        passages = list(passages)
        answers = [ro.get("answer_text", "") for ro in reader_outputs]
        reader_conf = [ro.get("confidence", 0.0) for ro in reader_outputs]
        no_answer_prob = [ro.get("no_answer_prob", 0.0) for ro in reader_outputs]
        # Robustness: pad missing per-passage reader outputs with
        # "no answer" entries so the batch is never empty.
        n_passages = len(passages)
        if len(answers) < n_passages:
            answers += [""] * (n_passages - len(answers))
        if len(reader_conf) < n_passages:
            reader_conf += [0.0] * (n_passages - len(reader_conf))
        if len(no_answer_prob) < n_passages:
            no_answer_prob += [1.0] * (n_passages - len(no_answer_prob))

        if n_passages == 0:
            return CERVPrediction(
                confidence=0.0,
                abstain=True,
                answer_text="",
                passage_id=0,
                usefulness_scores=[],
                support_scores=[],
                weights=[],
                reader_confidence=0.0,
                no_answer_prob=0.0,
            )

        input_ids_all = []
        attention_mask_all = []
        for p, a in zip(passages, answers):
            q_toks = tokenizer.tokenize(question)
            p_toks = tokenizer.tokenize(p)
            a_toks = tokenizer.tokenize(a)
            max_p = max_seq_len - len(q_toks) - len(a_toks) - 4
            if max_p < 1:
                max_p = 1
            p_win = p_toks[:max_p]
            tokens = ["[CLS]"] + q_toks + ["[SEP]"] + p_win + ["[SEP]"] \
                + a_toks + ["[SEP]"]
            ids = tokenizer.convert_tokens_to_ids(tokens)
            mask = [1] * len(ids)
            pad = max_seq_len - len(ids)
            ids += [tokenizer.pad_token_id] * pad
            mask += [0] * pad
            input_ids_all.append(ids)
            attention_mask_all.append(mask)

        input_ids_t = torch.tensor(input_ids_all, dtype=torch.long).to(self.device)
        mask_t = torch.tensor(attention_mask_all, dtype=torch.long).to(self.device)

        # One question (n_items=1) whose rows are the k retrieved passages.
        # item_offsets must therefore be [0, k] so that the single item's
        # passage slice is u[0:k], v[0:k], cls[0:k].
        offsets = [0, len(passages)]

        with torch.no_grad():
            out = self.forward(
                input_ids_t, mask_t, offsets,
                reader_confidence=torch.tensor(reader_conf, device=self.device),
                reader_no_answer_prob=torch.tensor(no_answer_prob, device=self.device),
                retrieval_scores=torch.tensor(retrieval_scores, device=self.device),
                retrieval_ranks=torch.tensor(
                    retrieval_ranks, dtype=torch.float32, device=self.device),
                score_margins=torch.tensor(score_margins, device=self.device),
                n_items=1,
            )

        confidence = float(out["confidence"][0])
        u_list = [float(x) for x in out["u"]]
        v_list = [float(x) for x in out["v"]]
        alpha_list = [float(x) for x in out["item_weights"][0]]

        # Select the passage with the highest reader confidence; if its
        # reader output is a no-answer, the candidate answer is empty.
        if reader_conf:
            best_idx = int(max(range(len(reader_conf)),
                                key=lambda i: reader_conf[i]))
        else:
            best_idx = 0
        best_is_no_answer = True
        if reader_outputs and best_idx < len(reader_outputs):
            best_is_no_answer = bool(
                reader_outputs[best_idx].get("is_no_answer", False))
        abstain = confidence < threshold
        answer_text = "" if (abstain or best_is_no_answer) else answers[best_idx]

        return CERVPrediction(
            confidence=confidence,
            abstain=abstain,
            answer_text=answer_text,
            passage_id=best_idx,
            usefulness_scores=u_list,
            support_scores=v_list,
            weights=alpha_list,
            reader_confidence=reader_conf[best_idx] if reader_conf else 0.0,
            no_answer_prob=no_answer_prob[best_idx] if no_answer_prob else 0.0,
        )
