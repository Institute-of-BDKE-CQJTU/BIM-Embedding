import numpy as np
from lib.Helper import Helper
from rdflib.namespace import RDF, RDFS
from torch.utils.data import Dataset


class MTL_Train_Dataset(Dataset):

    def __init__(self, train_data, entity2idx=None, relation2idx=None, selected_tasks=None):
        if selected_tasks is not None:
            filtered_data = []
            for triple in train_data:
                try:
                    triple_type = Helper.judge_triple_type(triple)
                    if triple_type in selected_tasks:
                        filtered_data.append(triple)
                except ValueError:
                    continue
            self.data = filtered_data
            print(f"MTL_Train_Dataset: filtered {len(self.data)} triples belonging to selected tasks from {len(train_data)} total triples")
        else:
            self.data = train_data
            selected_tasks = [1, 2, 3, 4, 5]

        self.selected_tasks = selected_tasks

        if entity2idx != None and relation2idx != None:
            self.entity2idx = entity2idx
            self.relation2idx = relation2idx

        self.label_dict = {0: [0] * len(selected_tasks)}
        task_to_index = {task: idx for idx, task in enumerate(selected_tasks)}

        for task in selected_tasks:
            label = [0.0] * len(selected_tasks)
            label[task_to_index[task]] = 1.0
            self.label_dict[task] = label


    def __len__(self):
        return len(self.data)


    def __getitem__(self, index):
        triple = self.data[index]
        triple_type = Helper.judge_triple_type(triple=triple)
        label = self.label_dict[triple_type]
        triple_idx = [self.entity2idx[triple[0]], self.relation2idx[triple[1]], self.entity2idx[triple[2]]]

        neg_triple = Helper.get_negative_sample(
            triple=triple,
            allowed_entities=self.entity2idx,
        )
        neg_label = self.label_dict[0]
        neg_triple_idx = [self.entity2idx[neg_triple[0]], self.relation2idx[neg_triple[1]], self.entity2idx[neg_triple[2]]]

        return [[triple_idx, label], [neg_triple_idx, neg_label], triple_type]




class MTL_Evaluate_Dataset(Dataset):
    def __init__(self, data, entity2idx=None, relation2idx=None, args=None, neg_sample_ratio=1, selected_tasks=None, fixed_negatives=None):
        if selected_tasks is not None:
            filtered_data = []
            for triple in data:
                try:
                    triple_type = Helper.judge_triple_type(triple)
                    if triple_type in selected_tasks:
                        filtered_data.append(triple)
                except ValueError:
                    continue
            self.data = filtered_data
            print(f"MTL_Evaluate_Dataset: filtered {len(self.data)} triples belonging to selected tasks from {len(data)} total triples")
        else:
            self.data = data
            selected_tasks = [1, 2, 3, 4, 5]

        self.selected_tasks = selected_tasks
        self.args = args
        self.neg_sample_ratio = neg_sample_ratio
        self.fixed_negatives = fixed_negatives
        if fixed_negatives is not None and (
            len(fixed_negatives) != len(self.data)
            or any(len(group) != neg_sample_ratio for group in fixed_negatives)
        ):
            raise ValueError("Fixed negatives do not match the evaluation positives")
        self.samples = []

        if entity2idx != None and relation2idx != None:
            self.entity2idx = entity2idx
            self.relation2idx = relation2idx

        self._prepare_samples()

    def _prepare_samples(self):
        for index, triple in enumerate(self.data):
            triple_type = Helper.judge_triple_type(triple)

            triple_idx = [self.entity2idx[triple[0]], self.relation2idx[triple[1]], self.entity2idx[triple[2]]]
            self.samples.append((triple_idx, 1, triple_type))

            for negative_index in range(self.neg_sample_ratio):
                if self.fixed_negatives is None:
                    neg_triple = Helper.get_negative_sample(
                        triple, allowed_entities=self.entity2idx,
                    )
                else:
                    neg_triple = self.fixed_negatives[index][negative_index]
                neg_triple_idx = [self.entity2idx[neg_triple[0]], self.relation2idx[neg_triple[1]], self.entity2idx[neg_triple[2]]]
                self.samples.append((neg_triple_idx, 0, triple_type))

    def __len__(self):
        return len(self.samples)


    def __getitem__(self, index):
        triple_idx, label, triple_type = self.samples[index]
        return np.array(triple_idx), label, triple_type


class MTL_Valid_Dataset(Dataset):
    def __init__(self, data, entity2idx=None, relation2idx=None, selected_tasks=None):
        if selected_tasks is not None:
            filtered_data = []
            for triple in data:
                try:
                    triple_type = Helper.judge_triple_type(triple)
                    if triple_type in selected_tasks:
                        filtered_data.append(triple)
                except ValueError:
                    continue
            self.data = filtered_data
            print(f"MTL_Valid_Dataset: filtered {len(self.data)} triples belonging to selected tasks from {len(data)} total triples")
        else:
            self.data = data
            selected_tasks = [1, 2, 3, 4, 5]

        self.selected_tasks = selected_tasks

        if entity2idx != None and relation2idx != None:
            self.entity2idx = entity2idx
            self.relation2idx = relation2idx

        self.label_dict = {0: [0] * len(selected_tasks)}
        task_to_index = {task: idx for idx, task in enumerate(selected_tasks)}

        for task in selected_tasks:
            label = [0.0] * len(selected_tasks)
            label[task_to_index[task]] = 1.0
            self.label_dict[task] = label


    def __len__(self):
        return len(self.data)


    def __getitem__(self, index):
        triple = self.data[index]
        triple_type = Helper.judge_triple_type(triple)

        label = self.label_dict[triple_type]
        triple_idx = [self.entity2idx[triple[0]], self.relation2idx[triple[1]], self.entity2idx[triple[2]]]

        return triple_idx, label, triple_type
