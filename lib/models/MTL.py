import os
import math
import numpy as np
import torch
import pickle
import torch.nn as nn
from tqdm import tqdm
from lib.Helper import Helper
from collections import defaultdict
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import precision_recall_fscore_support, accuracy_score



class MultiObjectLoss(nn.Module):

    def __init__(
        self,
        ema_alpha,
        num_tasks=5,
        task_ids=None,
    ) -> None:
        super(MultiObjectLoss, self).__init__()
        self.ema_alpha = ema_alpha
        self.num_tasks = num_tasks
        self.task_ids = (
            list(task_ids)
            if task_ids is not None
            else list(range(num_tasks))
        )

        self.register_buffer(
            'weights',
            torch.ones(num_tasks, dtype=torch.float32),
        )
        self.register_buffer(
            'a',
            torch.zeros(num_tasks, dtype=torch.float32),
        )
        self.register_buffer(
            'b',
            torch.zeros(num_tasks, dtype=torch.float32),
        )
        self.register_buffer(
            's',
            torch.ones(num_tasks, dtype=torch.float32) * 1e-5,
        )

        self.bce_loss = nn.BCELoss()

    @staticmethod
    def _smooth_targets(targets, epsilon):
        return targets * (1.0 - epsilon) + epsilon / 2.0

    def forward(self, outputs, labels, task_types, is_train=True):
        losses = []
        for i, task_id in enumerate(self.task_ids):
            probs = outputs[i][:, 0]

            own_mask = task_types == task_id
            batch_size = max(int(probs.shape[0]), 1)
            loss = probs.sum() * 0.0
            if torch.any(own_mask):
                own_targets = self._smooth_targets(labels[own_mask, i], 0.05)
                loss = loss + (own_mask.sum().float() / batch_size) * self.bce_loss(
                    probs[own_mask], own_targets
                )
            cross_mask = ~own_mask
            if torch.any(cross_mask):
                cross_targets = torch.zeros_like(probs[cross_mask])
                loss = loss + (cross_mask.sum().float() / batch_size) * self.bce_loss(
                    probs[cross_mask], cross_targets
                )
            losses.append(loss)

        losses = torch.stack(losses)

        if is_train:
            with torch.no_grad():
                self.a = self.ema_alpha * self.a + (1 - self.ema_alpha) * (losses ** 2)
                self.b = self.ema_alpha * self.b + (1 - self.ema_alpha) * losses

                temp = torch.sqrt(torch.clamp(self.a - self.b ** 2, min=0))
                self.s = torch.clamp(temp, min=1e-5)

                inv_s = 1.0 / self.s
                summary = torch.sum(inv_s)
                self.weights = (self.num_tasks * inv_s) / summary

        total_loss = torch.sum(self.weights * losses)

        return total_loss




class MTL(nn.Module):

    def __init__(self, entity_embeddings, relation_embeddings, idx2entity, idx2relation, params=None, device="cpu"):
        super(MTL, self).__init__()
        self.p = params
        self.device = device

        entity_embeddings_tensor = torch.as_tensor(
            np.asarray(entity_embeddings, dtype=np.float32),
            dtype=torch.float32,
            device=device
        )
        relation_embeddings_tensor = torch.as_tensor(
            np.asarray(relation_embeddings, dtype=np.float32),
            dtype=torch.float32,
            device=device
        )

        self.register_buffer(
            'entity_embeddings_base',
            entity_embeddings_tensor
        )
        self.register_buffer(
            'relation_embeddings_base',
            relation_embeddings_tensor
        )

        self.entity_embedding_delta = nn.Parameter(
            torch.zeros_like(entity_embeddings_tensor)
        )
        self.relation_embedding_delta = nn.Parameter(
            torch.zeros_like(relation_embeddings_tensor)
        )

        self.embedding_update_scale = float(
            getattr(params, 'embedding_update_scale', 0.3)
        )

        self.idx2entity = idx2entity
        self.idx2relation = idx2relation

        self.selected_tasks = getattr(params, 'selected_tasks', [1, 2, 3, 4, 5])
        self.num_tasks = len(self.selected_tasks)
        self.task_to_index = {task: idx for idx, task in enumerate(self.selected_tasks)}

        print(f"MTL Model Initialization - Selected Tasks: {self.selected_tasks}")
        print(f"Task to Index Mapping: {self.task_to_index}")

        self.loss_func = MultiObjectLoss(
            self.p.ema_alpha,
            self.num_tasks,
            task_ids=self.selected_tasks,
        )

        self.prediction_heads = nn.ModuleDict()
        task_names = {
            1: "sub_class_pred_head",
            2: "class_assert_pred_head", 
            3: "class_obj_prop_pred_head",
            4: "obj_prop_pred_head",
            5: "data_prop_pred_head"
        }
        
        for task_id in self.selected_tasks:
            head_name = task_names[task_id]
            self.prediction_heads[head_name] = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.p.embed_dim*3, self.p.hidden_size),
                nn.ReLU(),
                nn.Linear(self.p.hidden_size, 1),
                nn.Sigmoid()
            )


    def forward(self, samples, neg_ents=None):
        triple_embeds = list()
        for sample in samples:
            idx0 = sample[0].item() if torch.is_tensor(sample[0]) else int(sample[0])
            idx1 = sample[1].item() if torch.is_tensor(sample[1]) else int(sample[1])
            idx2 = sample[2].item() if torch.is_tensor(sample[2]) else int(sample[2])

            subject_embedding = (
                self.entity_embeddings_base[idx0]
                + self.embedding_update_scale
                * self.entity_embedding_delta[idx0]
            )
            relation_embedding = (
                self.relation_embeddings_base[idx1]
                + self.embedding_update_scale
                * self.relation_embedding_delta[idx1]
            )
            object_embedding = (
                self.entity_embeddings_base[idx2]
                + self.embedding_update_scale
                * self.entity_embedding_delta[idx2]
            )

            sample_tensor = torch.stack([
                subject_embedding,
                relation_embedding,
                object_embedding
            ])

            triple_embed = sample_tensor.reshape((1, -1))[0]
            triple_embeds.append(triple_embed)

        triple_embeds_tensor = torch.stack(triple_embeds)

        outputs = []
        task_names = {
            1: "sub_class_pred_head",
            2: "class_assert_pred_head",
            3: "class_obj_prop_pred_head",
            4: "obj_prop_pred_head",
            5: "data_prop_pred_head"
        }

        for task_id in self.selected_tasks:
            head_name = task_names[task_id]
            logits = self.prediction_heads[head_name](triple_embeds_tensor)
            outputs.append(logits)

        return outputs

    def _mean_valid_f1(self, valid_dataloader):
        self.eval()
        y_true = {task: [] for task in self.selected_tasks}
        y_pred = {task: [] for task in self.selected_tasks}

        with torch.no_grad():
            for samples, labels, task_types in valid_dataloader:
                for i in range(len(samples)):
                    task_type = task_types[i]
                    if task_type not in self.task_to_index:
                        continue
                    predictions = self.forward([samples[i]])
                    prob = predictions[self.task_to_index[task_type]].item()
                    y_true[task_type].append(int(labels[i]))
                    y_pred[task_type].append(1 if prob >= 0.5 else 0)

        f1_scores = []
        for task in self.selected_tasks:
            if len(y_true[task]) == 0:
                continue
            _, _, f1, _ = precision_recall_fscore_support(
                y_true[task], y_pred[task], average='binary', zero_division=0
            )
            f1_scores.append(f1)
        return float(np.mean(f1_scores)) if f1_scores else 0.0

    def run_training(self, train_dataloader, valid_dataloader, selection_dataloader=None):
        model_save_dir = os.path.join(
            self.p.related_file_save_path,
            self.p.mtl_model_save_path,
        )
        os.makedirs(model_save_dir, exist_ok=True)

        embedding_delta_params = [
            self.entity_embedding_delta,
            self.relation_embedding_delta
        ]
        embedding_delta_param_names = {
            'entity_embedding_delta',
            'relation_embedding_delta'
        }
        other_trainable_params = [
            param
            for name, param in self.named_parameters()
            if name not in embedding_delta_param_names
        ]

        optimizer = torch.optim.AdamW([
            {
                'params': other_trainable_params,
                'lr': self.p.lr,
                'weight_decay': self.p.l2
            },
            {
                'params': embedding_delta_params,
                'lr': self.p.lr * 0.05,
                'weight_decay': 0.0
            }
        ])

        sheduler = StepLR(optimizer, step_size=self.p.step_size, gamma=self.p.gamma)

        patience = self.p.patience
        best_val_loss = float('inf')
        best_selection_score = float('-inf')
        current_patience = 0

        epoch_losses = {"train":[], "valid":[]}
        for epoch in range(self.p.epoch):

            self.train()
            epoch_loss = 0.0
            for batch in tqdm(train_dataloader, desc=f'Train Epoch {epoch + 1}/{self.p.epoch}'):               

                optimizer.zero_grad()

                samples, labels, task_types = batch
                samples = torch.tensor(samples, device=self.device)
                labels = torch.tensor(labels, device=self.device)
                task_types = torch.tensor(task_types, device=self.device)

                outputs = self.forward(samples)
                loss = self.loss_func(outputs, labels, task_types)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_dataloader)
            epoch_losses['train'].append(avg_loss)
            print(f'Epoch {epoch + 1}/{self.p.epoch}: Loss {avg_loss:.4f}')

            self.eval()
            with torch.no_grad():
                valid_total_loss = 0.0
                for batch in tqdm(valid_dataloader, desc=f'Valid Epoch {epoch + 1}/{self.p.epoch}'):

                    samples, labels, task_types = batch
                    samples = torch.tensor(samples, device=self.device)
                    labels = torch.tensor(labels, device=self.device)
                    task_types = torch.tensor(task_types, device=self.device)

                    outputs = self.forward(samples)
                    loss = self.loss_func(outputs, labels, task_types, is_train=False)
                    
                    valid_total_loss += loss.item()
            
                valid_avg_loss = valid_total_loss / len(valid_dataloader)
                epoch_losses['valid'].append(valid_avg_loss)
                print(f'Epoch {epoch + 1}/{self.p.epoch}: Loss {valid_avg_loss:.4f}')

            if (epoch + 1) % 5 == 0:
                torch.save(self, self.p.related_file_save_path + self.p.mtl_model_save_path + f"MTL_{epoch+1}.pth")

            if selection_dataloader is not None:
                selection_score = self._mean_valid_f1(selection_dataloader)
                print(f'Epoch {epoch + 1}/{self.p.epoch}: Valid Mean F1 {selection_score:.4f}')
                improved = selection_score > best_selection_score
                if improved:
                    best_selection_score = selection_score
                    torch.save(self, self.p.related_file_save_path + self.p.mtl_model_save_path + "MTL_best.pth")
            else:
                improved = valid_avg_loss < best_val_loss
                if improved:
                    best_val_loss = valid_avg_loss
                    torch.save(self, self.p.related_file_save_path + self.p.mtl_model_save_path + "MTL_best.pth")

            if self.p.early_stop:
                if improved:
                    current_patience = 0
                else:
                    current_patience += 1
                    if current_patience >= patience:
                        print(f"Early stopping triggered at epoch {epoch + 1}!")
                        break

            self.write_training_losses(epoch_losses)

            sheduler.step()

        return epoch_losses
    

    def write_training_losses(self, epoch_losses):
        with open(self.p.related_file_save_path+"MTL_losses.pkl", 'wb') as f:
            pickle.dump(epoch_losses, f)

    
    def evaluate(self, test_dataloader, threshold=0.5):
        self.eval()
        task_predictions = {}
        for task_id in self.selected_tasks:
            task_predictions[task_id] = {'y_true': [], 'y_pred': [], 'y_scores': []}

        with torch.no_grad():
            for batch_idx, (samples, labels, task_types) in enumerate(test_dataloader):
                for i in range(len(samples)):
                    sample = samples[i]
                    true_label = labels[i]
                    task_type = task_types[i]

                    predictions = self.forward([sample])

                    if task_type in self.task_to_index:
                        task_index = self.task_to_index[task_type]
                        logits = predictions[task_index]
                    else:
                        continue

                    prob = logits.item()
                    pred_label = 1 if prob >= threshold else 0

                    task_predictions[task_type]['y_true'].append(true_label)
                    task_predictions[task_type]['y_pred'].append(pred_label)
                    task_predictions[task_type]['y_scores'].append(prob)
                
                if batch_idx % 100 == 0:
                    print(f"Processed {batch_idx} batches")

        with open(self.p.related_file_save_path+"evaluation_record.txt", 'w') as eval_record_file:
            eval_record_file.write("Final Evaluation Results:\n")
            for task_type in task_predictions:
                if len(task_predictions[task_type]['y_true']) > 0:
                    y_true = task_predictions[task_type]['y_true']
                    y_pred = task_predictions[task_type]['y_pred']
                    
                    precision, recall, f1, _ = precision_recall_fscore_support(
                        y_true, y_pred, average='binary', zero_division=0
                    )
                    accuracy = accuracy_score(y_true, y_pred)
                    
                    result_str = f"Task {Helper.task_name_dict[task_type]}: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}, Accuracy={accuracy:.4f}"
                    print(result_str)
                    eval_record_file.write(result_str + "\n")

        all_y_true = []
        all_y_pred = []
        for task_type in task_predictions:
            all_y_true.extend(task_predictions[task_type]['y_true'])
            all_y_pred.extend(task_predictions[task_type]['y_pred'])
        
        if len(all_y_true) > 0:
            overall_precision, overall_recall, overall_f1, _ = precision_recall_fscore_support(
                all_y_true, all_y_pred, average='binary', zero_division=0
            )
            overall_accuracy = accuracy_score(all_y_true, all_y_pred)
            
            overall_result = f"Overall: Precision={overall_precision:.4f}, Recall={overall_recall:.4f}, F1={overall_f1:.4f}, Accuracy={overall_accuracy:.4f}"
            with open(self.p.related_file_save_path+"evaluation_record.txt", 'a') as eval_record_file:
                eval_record_file.write(overall_result + "\n")
        
        return task_predictions

