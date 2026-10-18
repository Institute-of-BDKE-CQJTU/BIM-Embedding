import sys
import torch
import pickle
import rdflib
import random
import hashlib
import numpy as np
from collections import defaultdict
from rdflib.namespace import RDF, RDFS
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForMaskedLM, BertConfig
from lib.HeldOutTripleFilter import load_uri_triples
from lib.Label import label_item


class Helper(object):
    CLASS_SUBSUMPTION = 1
    CLASS_MEMBERSHIP = 2
    OBJECT_PROPERTY = 3
    INDIVIDUAL_OBJECT_PROPERTY = 4
    INDIVIDUAL_DATA_PROPERTY = 5
    task_name_dict = {
        1: "Class Subsumption",
        2: "Class Membership",
        3: "Object Property",
        4: "Individual Object Property",
        5: "Individual Data Property"
    }

    classes = list()
    individuals = list()
    obj_props = list()
    data_props = list()
    all_triples = set()
    superclass_closure = dict()
    types_by_entity = dict()
    object_property_values = dict()
    _rng = random.Random(0)
    _rng_seed = 0


    @classmethod
    def set_rng_seed(self, seed):
        Helper._rng_seed = int(seed)
        Helper._rng = random.Random(int(seed))


    @classmethod
    def _make_neg_rng(self, triple, seed=None):
        sample_seed = Helper._rng_seed if seed is None else int(seed)
        key = "{}|{}|{}|{}".format(
            sample_seed, triple[0], triple[1], triple[2]
        ).encode("utf-8")
        digest = hashlib.sha256(key).digest()
        return random.Random(int.from_bytes(digest, "big"))


    def __init__(self) -> None:
        pass


    @classmethod
    def get_entities_and_props(self, pickle_file_path, rdf_file_path):
        with open(pickle_file_path, 'rb') as f:
            entity_props_dict = pickle.load(f)

        Helper.classes = sorted(entity_props_dict['classes'])
        Helper.individuals = sorted(entity_props_dict['individuals'])
        Helper.obj_props = sorted(entity_props_dict['obj_props'])
        Helper.data_props = sorted(entity_props_dict['data_props'])
        graph = rdflib.Graph().parse(rdf_file_path)
        Helper.all_triples = set()
        for s, p, o in graph:
            Helper.all_triples.add((str(s), str(p), str(o)))

        Helper._build_task_entailment_index()


    @classmethod
    def _build_task_entailment_index(self):
        direct_superclasses = defaultdict(set)
        types_by_entity = defaultdict(set)
        object_property_values = defaultdict(set)
        class_set = set(Helper.classes)
        property_set = set(Helper.obj_props).union(Helper.data_props)

        for subject, predicate, obj in Helper.all_triples:
            if predicate == str(RDFS.subClassOf):
                direct_superclasses[subject].add(obj)
            elif predicate == str(RDF.type):
                types_by_entity[subject].add(obj)
            elif subject in class_set and predicate in property_set:
                object_property_values[(subject, predicate)].add(obj)

        superclass_closure = {}
        hierarchy_nodes = class_set.union(direct_superclasses.keys())
        for superclasses in direct_superclasses.values():
            hierarchy_nodes.update(superclasses)

        for cls in hierarchy_nodes:
            entailed_superclasses = {cls}
            pending = list(direct_superclasses.get(cls, ()))
            while pending:
                superclass = pending.pop()
                if superclass in entailed_superclasses:
                    continue
                entailed_superclasses.add(superclass)
                pending.extend(direct_superclasses.get(superclass, ()))
            superclass_closure[cls] = entailed_superclasses

        Helper.superclass_closure = superclass_closure
        Helper.types_by_entity = dict(types_by_entity)
        Helper.object_property_values = dict(object_property_values)


    @classmethod
    def is_logically_entailed(self, sample):
        subject, predicate, obj = sample
        if (subject, predicate, obj) in Helper.all_triples:
            return True

        if predicate == str(RDFS.subClassOf):
            return obj in Helper.superclass_closure.get(subject, ())

        if predicate == str(RDF.type):
            for asserted_type in Helper.types_by_entity.get(subject, ()):
                if obj in Helper.superclass_closure.get(asserted_type, (asserted_type,)):
                    return True
            return False

        if subject in Helper.classes and predicate in Helper.obj_props + Helper.data_props:
            subject_ancestors = Helper.superclass_closure.get(subject, (subject,))
            for ancestor in subject_ancestors:
                for asserted_obj in Helper.object_property_values.get((ancestor, predicate), ()):
                    if obj == asserted_obj:
                        return True
                    if obj in Helper.superclass_closure.get(asserted_obj, ()):
                        return True

        return False


    @classmethod
    def judge_triple_type(self, triple):
        if len(Helper.classes) == 0:
            print("Entities and properties are empty, please call get_entities_and_props() first!")
            sys.exit()

        s, p, o = triple[0], triple[1], triple[2]
        if p == str(RDFS.subClassOf):
            return Helper.CLASS_SUBSUMPTION
        elif p == str(RDF.type):
            return Helper.CLASS_MEMBERSHIP
        elif (p in Helper.obj_props or p in Helper.data_props) and s in Helper.classes:
            return Helper.OBJECT_PROPERTY
        elif p in Helper.obj_props and s in Helper.individuals and o in Helper.individuals:
            return Helper.INDIVIDUAL_OBJECT_PROPERTY
        elif p in Helper.data_props and s in Helper.individuals:
            return Helper.INDIVIDUAL_DATA_PROPERTY
        else:
            raise ValueError(f"Unrecognized triple type!\nSubject(s): {s}\nPredicate(p): {p}\nObject(o): {o}\nPlease check if the triple conforms to the predefined type rules.")


    @classmethod
    def get_negative_sample(self, triple, allowed_entities=None, seed=None):
        triple_type = Helper.judge_triple_type(triple=triple)

        replace_index = -1
        neg_sample_candidate_entities = list()
        if triple_type == Helper.CLASS_SUBSUMPTION or triple_type == Helper.CLASS_MEMBERSHIP or triple_type == Helper.OBJECT_PROPERTY:
            if triple[2] in Helper.classes:
                replace_index = 2
            else:
                replace_index = 0
            neg_sample_candidate_entities = Helper.classes
        elif triple_type == Helper.INDIVIDUAL_OBJECT_PROPERTY or triple_type == Helper.INDIVIDUAL_DATA_PROPERTY:
            replace_index = 0
            neg_sample_candidate_entities = Helper.individuals

        if allowed_entities is not None:
            neg_sample_candidate_entities = [
                entity
                for entity in neg_sample_candidate_entities
                if entity in allowed_entities
            ]

        if len(neg_sample_candidate_entities) == 0:
            raise ValueError("No candidate entities are available for negative sampling")

        rng = Helper._make_neg_rng(triple, seed=seed)
        for _ in range(100):
            random_index = rng.randint(0, len(neg_sample_candidate_entities) - 1)
            random_entity = neg_sample_candidate_entities[random_index]
            if random_entity == triple[replace_index]:
                continue
            neg_sample = triple[:]
            neg_sample[replace_index] = random_entity
            if not Helper.is_logically_entailed(neg_sample):
                return neg_sample

        for random_entity in neg_sample_candidate_entities:
            if random_entity == triple[replace_index]:
                continue
            neg_sample = triple[:]
            neg_sample[replace_index] = random_entity
            if not Helper.is_logically_entailed(neg_sample):
                return neg_sample

        raise ValueError("No non-entailed negative sample exists for triple: {}".format(triple))


    @classmethod
    def judge_pos_or_neg(self, sample):
        if len(Helper.all_triples) == 0:
            print("Please call get_entities_and_props() first to get all triples")
            sys.exit()

        return Helper.is_logically_entailed(sample)


    @classmethod
    def get_balanced_test_samples(self, test_data, neg_sample_ratio=1):
        balanced_samples = []

        for triple in test_data:
            triple_type = Helper.judge_triple_type(triple)

            balanced_samples.append((triple, 1, triple_type))

            for _ in range(neg_sample_ratio):
                neg_triple = Helper.get_negative_sample(triple)
                balanced_samples.append((neg_triple, 0, triple_type))

        return balanced_samples

    @classmethod
    def custom_train_dataloader_collate_func(self, batch):
        samples = list()
        labels = list()
        task_ids = list()
        for sample in batch:
            samples.append(sample[0][0])
            labels.append(sample[0][1])
            task_ids.append(sample[2])

            samples.append(sample[1][0])
            labels.append(sample[1][1])
            task_ids.append(sample[2])


        return (
            np.array(samples),
            np.array(labels, dtype=np.float32),
            np.array(task_ids, dtype=np.int64),
        )


    @classmethod
    def get_triples_with_candidate_entity(self, triple):
        triple_type = Helper.judge_triple_type(triple=triple)

        replace_index = -1
        candidate_entities = list()
        if triple_type == Helper.CLASS_SUBSUMPTION or triple_type == Helper.CLASS_MEMBERSHIP or triple_type == Helper.OBJECT_PROPERTY:
            if triple[2] in Helper.classes:
                replace_index = 2
            else:
                replace_index = 0
            candidate_entities = Helper.classes
        elif triple_type == Helper.INDIVIDUAL_OBJECT_PROPERTY or triple_type == Helper.INDIVIDUAL_DATA_PROPERTY:
            replace_index = 0
            candidate_entities = Helper.individuals

        true_candidate_entity = list()
        candidate_triples = list()
        true_candidate_entity.append(triple[-1])
        candidate_triples.append(triple)
        for entity in candidate_entities:
            if entity == triple[replace_index]:
                continue

            candidate_triple = triple[:]
            candidate_triple[replace_index] = entity

            if not Helper.judge_pos_or_neg(candidate_triple):
                true_candidate_entity.append(entity)
                candidate_triples.append(candidate_triple)

        return true_candidate_entity, candidate_triples


    @classmethod
    def custom_valid_dataloader_collate_func(self, batch):
        samples = list()
        labels = list()
        task_ids = list()
        for item in batch:
            samples.append(item[0])
            labels.append(item[1])
            task_ids.append(item[2])

        return (
            np.array(samples),
            np.array(labels, dtype=np.float32),
            np.array(task_ids, dtype=np.int64),
        )

    @classmethod
    def custom_evaluate_dataloader_collate_func(self, batch):
        samples = []
        labels = []
        task_types = []

        for item in batch:
            samples.append(item[0])
            labels.append(item[1])
            task_types.append(item[2])

        return np.array(samples), np.array(labels), np.array(task_types)


    @classmethod
    def _ontology_uri_keys(cls, related_file_save_path):
        with open(related_file_save_path + 'entities_props_dict.pkl', 'rb') as f:
            entity_props_dict = pickle.load(f)
        return (
            set(entity_props_dict['classes'])
            | set(entity_props_dict['individuals'])
            | set(entity_props_dict['obj_props'])
            | set(entity_props_dict['data_props'])
        )

    @classmethod
    def knowledge_extraction(self, args, device):
        related_file_save_path = args.related_file_save_path
        bert_config = BertConfig.from_pretrained(related_file_save_path + args.lm_save_path + args.fine_tuned_lm)
        bert_config.output_hidden_states = True
        tokenizer = BertTokenizer.from_pretrained(args.lm_file_path)
        bert_model = BertForMaskedLM.from_pretrained(related_file_save_path + args.lm_save_path + args.fine_tuned_lm, config=bert_config).bert
        bert_model.to(device)
        for param in bert_model.parameters():
            param.requires_grad = False

        ontology_suffix = ".xml"
        graph = rdflib.Graph()
        graph.parse(related_file_save_path + args.ontology_name + ontology_suffix)

        held_out_triples = set()
        if getattr(args, 'held_out_triples', False):
            _, valid_held_out_triples = load_uri_triples(
                related_file_save_path + 'triple_valid_with_owl2vec.txt'
            )
            _, test_held_out_triples = load_uri_triples(
                related_file_save_path + 'triple_test_with_owl2vec.txt'
            )
            held_out_triples = valid_held_out_triples.union(
                test_held_out_triples
            )

        entity_prop_uncased = []
        entity_prop_cased = []
        with open(related_file_save_path+'entities_props.txt', 'r') as f:
            for word in f.readlines():
                word = word.replace('\n', '')
                entity_prop_cased.append(word)
                entity_prop_uncased.append(word.lower())

        with open(related_file_save_path+'entity_to_text_dict.pkl', 'rb') as f:
            entity_prop_2_anno_dict = pickle.load(f)

        def entity_text(item):
            text = entity_prop_2_anno_dict.get(item)
            if isinstance(text, str) and text.strip():
                return text

            fallback = " ".join(
                label_item(item=str(item), uri_labels_dict={})
            ).strip()
            return fallback or str(item)

        def encode_single_item(item):
            text = entity_text(item)
            inputs_ids = tokenizer.encode_plus(
                text, return_tensors="pt", max_length=512
            )
            batch_encoding = inputs_ids['input_ids'].to(device)
            outputs = bert_model(input_ids=batch_encoding)

            hidden_states = outputs.hidden_states[1:]
            all_token_embeddings = []
            for hidden_state in hidden_states:
                content_tokens = hidden_state[0][1:-1]
                for token_embedding in content_tokens:
                    all_token_embeddings.append(token_embedding)

            if all_token_embeddings:
                return torch.mean(
                    torch.stack(all_token_embeddings), dim=0
                )

            return outputs.last_hidden_state[0][0]

        print("Initial entity and property embeddings by fine tuned BERT ...")
        nodes = set()
        edges = set()
        embedding_dict = defaultdict(list)
        count = 0

        print("\tGet all embedding from bert ...")
        for s, p, o in graph:
            if isinstance(s, rdflib.term.BNode) or isinstance(p, rdflib.term.BNode) or isinstance(o, rdflib.term.BNode):
                continue
            if str(s).strip().replace('\n', '') == "" or str(p).strip().replace('\n', '') == "" or str(o).strip().replace('\n', '') == "":
                continue

            triple_list = [str(s).strip().replace('\n', ''), str(p).strip().replace('\n', ''), str(o).strip().replace('\n', '')]
            count += 1
            nodes.add(str(s).strip().replace('\n', ''))
            nodes.add(str(o).strip().replace('\n', ''))
            edges.add(str(p).strip().replace('\n', ''))

            if tuple(triple_list) in held_out_triples:
                continue

            sentences = []
            for item in triple_list:
                sentences.append(entity_text(item))
            print(f"Processing No.{count} triple: {sentences} ...")

            sample = " [SEP] ".join(sentences)
            inputs_ids = tokenizer.encode_plus(sample, return_tensors="pt", max_length=512)
            batch_encoding = inputs_ids['input_ids'].to(device)
            outputs = bert_model(input_ids=batch_encoding)

            bool_tensor = torch.eq(batch_encoding[0], 102)
            indices = torch.nonzero(bool_tensor).reshape((1, -1))[0].tolist()

            hidden_states = outputs.hidden_states[1:]
            temp_s_e_list = list()
            temp_p_e_list = list()
            temp_o_e_list = list()
            for hidden_state in hidden_states:
                hidden_state = hidden_state[0]
                s_tokens_e, p_tokens_e, o_tokens_e = hidden_state[1:indices[0]], hidden_state[indices[0]+1:indices[1]], hidden_state[indices[1]+1:indices[2]]
                for s_token_e in s_tokens_e:
                    temp_s_e_list.append(s_token_e)
                for p_token_e in p_tokens_e:
                    temp_p_e_list.append(p_token_e)
                for o_token_e in o_tokens_e:
                    temp_o_e_list.append(o_token_e)

            s_embedding = torch.mean(torch.stack(temp_s_e_list), dim=0)
            p_embedding = torch.mean(torch.stack(temp_p_e_list), dim=0)
            o_embedding = torch.mean(torch.stack(temp_o_e_list), dim=0)

            embedding_dict[triple_list[0]].append(s_embedding)
            embedding_dict[triple_list[1]].append(p_embedding)
            embedding_dict[triple_list[2]].append(o_embedding)

        final_embedding_dict = dict()
        for key in embedding_dict:
            embedding = torch.mean(torch.stack(embedding_dict[key]), dim=0).cpu().numpy()
            final_embedding_dict[key] = embedding

        missing_items = nodes.union(edges).difference(final_embedding_dict)
        for item in missing_items:
            item_embedding = encode_single_item(item)
            final_embedding_dict[item] = item_embedding.cpu().numpy()

        print("\tSave embedding dict object to file by pickle ...")
        with open(related_file_save_path + args.embeddings_save_file_name, 'wb') as f:
            pickle.dump(final_embedding_dict, f)
        print(f"End init entity and property embedding by pre-trained BERT, total entity and prop: {len(final_embedding_dict)}")

        embeddings_file_name = getattr(args, 'embeddings_file_name', None)
        if embeddings_file_name:
            onto_uri_keys = self._ontology_uri_keys(related_file_save_path)
            uri_only_embedding_dict = {
                k: final_embedding_dict[k]
                for k in onto_uri_keys
                if k in final_embedding_dict
            }
            uri_only_path = related_file_save_path + embeddings_file_name
            with open(uri_only_path, 'wb') as f:
                pickle.dump(uri_only_embedding_dict, f)
            print(f"\tSaved ontology URI-only embeddings ({len(uri_only_embedding_dict)} keys) to {uri_only_path}")

        with open(related_file_save_path+'nodes.txt', 'w') as f:
            for node in nodes:
                f.write(node+'\n')
        with open(related_file_save_path+'edges.txt', 'w') as f:
            for edge in edges:
                f.write(edge+'\n')


    @classmethod
    def build_mtl_training_datasets(self, args):
        related_file_save_path = args.related_file_save_path
        split_seed = getattr(args, 'split_seed', 42)

        train_ratio = 0.7
        valid_ratio = 0.1
        test_ratio = 0.2

        print("Start processing ...")
        if args.ontology_name not in ["foodon", "go"]:
            subclassof_triple_list = list()
            subclassof_graph = rdflib.Graph().parse(related_file_save_path+'subgraphs/subclassof.xml')
            for s, p, o in subclassof_graph:
                subclassof_triple_list.append([str(s), str(p), str(o)])
            subclassof_triple_list = sorted(set(tuple(item) for item in subclassof_triple_list))

            subclassof_train = list()
            subclassof_valid = list()
            subclassof_test = list()
            try:
                subclassof_train, temp_data = train_test_split(
                    subclassof_triple_list, test_size=(1-train_ratio),
                    random_state=split_seed, shuffle=True)
                subclassof_valid, subclassof_test = train_test_split(
                    temp_data, test_size=test_ratio/(test_ratio+valid_ratio),
                    random_state=split_seed, shuffle=True)

                print(f"subClassOf processing done, total triples: {len(subclassof_triple_list)}, train: {len(subclassof_train)}, valid: {len(subclassof_valid)}, test: {len(subclassof_test)}")
                print(f"Ratio: train:valid:test = {len(subclassof_train)/len(subclassof_triple_list):.4f}:{len(subclassof_valid)/len(subclassof_triple_list):.4f}:{len(subclassof_test)/len(subclassof_triple_list):.4f}\n")
            except:
                print("No such relation triples in the current ontology\n")
        else:
            subclassof_train = list()
            subclassof_valid = list()
            subclassof_test = list()
            with open(args.owl2vec_data_file_path + args.ontology_name + "/train.csv", 'r') as f:
                for line in f.readlines():
                    triple_temp = line.strip().split(',')
                    if triple_temp[2] == "1":
                        subclassof_train.append([triple_temp[0], str(RDFS.subClassOf), triple_temp[1]])
            with open(args.owl2vec_data_file_path + args.ontology_name + "/valid.csv", 'r') as f:
                for line in f.readlines():
                    triple_temp = line.strip().split(',')
                    subclassof_valid.append([triple_temp[0], str(RDFS.subClassOf), triple_temp[1]])
            with open(args.owl2vec_data_file_path + args.ontology_name + "/test.csv", 'r') as f:
                for line in f.readlines():
                    triple_temp = line.strip().split(',')
                    subclassof_test.append([triple_temp[0], str(RDFS.subClassOf), triple_temp[1]])
            owl2vec_total_count = len(subclassof_train) + len(subclassof_valid) + len(subclassof_test)

            print(f"subClassOf processing done, total triples: {owl2vec_total_count}, train: {len(subclassof_train)}, valid: {len(subclassof_valid)}, test: {len(subclassof_test)}")
            print(f"Ratio: train:valid:test = {len(subclassof_train)/owl2vec_total_count:.4f}:{len(subclassof_valid)/owl2vec_total_count:.4f}:{len(subclassof_test)/owl2vec_total_count:.4f}\n")

        subclassof_train = sorted(set(tuple(item) for item in subclassof_train))
        subclassof_valid = sorted(set(tuple(item) for item in subclassof_valid))
        subclassof_test = sorted(set(tuple(item) for item in subclassof_test))

        class_prop_triple_list = list()
        class_prop_graph = rdflib.Graph().parse(related_file_save_path+'subgraphs/class_props.xml')
        for s, p, o in class_prop_graph:
            class_prop_triple_list.append([str(s), str(p), str(o)])
        class_prop_triple_list = sorted(set(tuple(item) for item in class_prop_triple_list))

        class_prop_train = list()
        class_prop_valid = list()
        class_prop_test = list()
        try:
            class_prop_train, temp_data = train_test_split(
                class_prop_triple_list, test_size=(1-train_ratio),
                random_state=split_seed, shuffle=True)
            class_prop_valid, class_prop_test = train_test_split(
                temp_data, test_size=test_ratio/(test_ratio+valid_ratio),
                random_state=split_seed, shuffle=True)

            print(f"Class props processing done, total triples: {len(class_prop_triple_list)}, train: {len(class_prop_train)}, valid: {len(class_prop_valid)}, test: {len(class_prop_test)}")
            print(f"Ratio: train:valid:test = {len(class_prop_train)/len(class_prop_triple_list):.4f}:{len(class_prop_valid)/len(class_prop_triple_list):.4f}:{len(class_prop_test)/len(class_prop_triple_list):.4f}\n")
        except:
            print("No such relation triples in the current ontology")


        ind_type_triple_list = list()
        ind_type_graph = rdflib.Graph().parse(related_file_save_path+'subgraphs/ind_type.xml')
        for s, p, o in ind_type_graph:
            ind_type_triple_list.append([str(s), str(p), str(o)])
        ind_type_triple_list = sorted(set(tuple(item) for item in ind_type_triple_list))

        ind_type_train = list()
        ind_type_valid = list()
        ind_type_test = list()
        try:
            ind_type_train, temp_data = train_test_split(
                ind_type_triple_list, test_size=(1-train_ratio),
                random_state=split_seed, shuffle=True)
            ind_type_valid, ind_type_test = train_test_split(
                temp_data, test_size=test_ratio/(test_ratio+valid_ratio),
                random_state=split_seed, shuffle=True)

            print(f"Individual type processing done, total triples: {len(ind_type_triple_list)}, train: {len(ind_type_train)}, valid: {len(ind_type_valid)}, test: {len(ind_type_test)}")
            print(f"Ratio: train:valid:test = {len(ind_type_train)/len(ind_type_triple_list):.4f}:{len(ind_type_valid)/len(ind_type_triple_list):.4f}:{len(ind_type_test)/len(ind_type_triple_list):.4f}\n")
        except:
            print("No such relation triples in the current ontology\n")


        obj_prop_triple_list = list()
        obj_prop_graph = rdflib.Graph().parse(related_file_save_path+'subgraphs/obj_props.xml')
        for s, p, o in obj_prop_graph:
            obj_prop_triple_list.append([str(s), str(p), str(o)])
        obj_prop_triple_list = sorted(set(tuple(item) for item in obj_prop_triple_list))

        obj_prop_train = list()
        obj_prop_valid = list()
        obj_prop_test = list()
        try:
            obj_prop_train, temp_data = train_test_split(
                obj_prop_triple_list, test_size=(1-train_ratio),
                random_state=split_seed, shuffle=True)
            obj_prop_valid, obj_prop_test = train_test_split(
                temp_data, test_size=test_ratio/(test_ratio+valid_ratio),
                random_state=split_seed, shuffle=True)

            print(f"Object props processing done, total triples: {len(obj_prop_triple_list)}, train: {len(obj_prop_train)}, valid: {len(obj_prop_valid)}, test: {len(obj_prop_test)}")
            print(f"Ratio: train:valid:test = {len(obj_prop_train)/len(obj_prop_triple_list):.4f}:{len(obj_prop_valid)/len(obj_prop_triple_list):.4f}:{len(obj_prop_test)/len(obj_prop_triple_list):.4f}\n")
        except:
            print("No such relation triples in the current ontology\n")


        data_prop_triple_list = list()
        data_prop_graph = rdflib.Graph().parse(related_file_save_path+'subgraphs/data_props.xml')
        for s, p, o in data_prop_graph:
            data_prop_triple_list.append([str(s), str(p), str(o)])
        data_prop_triple_list = sorted(set(tuple(item) for item in data_prop_triple_list))

        data_prop_train = list()
        data_prop_valid = list()
        data_prop_test = list()
        try:
            data_prop_train, temp_data = train_test_split(
                data_prop_triple_list, test_size=(1-train_ratio),
                random_state=split_seed, shuffle=True)
            data_prop_valid, data_prop_test = train_test_split(
                temp_data, test_size=test_ratio/(test_ratio+valid_ratio),
                random_state=split_seed, shuffle=True)

            print(f"Data props processing done, total triples: {len(data_prop_triple_list)}, train: {len(data_prop_train)}, valid: {len(data_prop_valid)}, test: {len(data_prop_test)}")
            print(f"Ratio: train:valid:test = {len(data_prop_train)/len(data_prop_triple_list):.4f}:{len(data_prop_valid)/len(data_prop_triple_list):.4f}:{len(data_prop_test)/len(data_prop_triple_list):.4f}\n")
        except:
            print("No such relation triples in the current ontology\n")


        train_data = sorted(subclassof_train + class_prop_train + ind_type_train + obj_prop_train + data_prop_train)
        valid_data = sorted(subclassof_valid + class_prop_valid + ind_type_valid + obj_prop_valid + data_prop_valid)
        test_data = sorted(subclassof_test + class_prop_test + ind_type_test + obj_prop_test + data_prop_test)
        total_triple_num = len(train_data)+len(valid_data)+len(test_data)
        print(f"All triples processed, total: {total_triple_num}, train: {len(train_data)}, valid: {len(valid_data)}, test: {len(test_data)}")
        print(f"Ratio: train:valid:test = {len(train_data)/total_triple_num:.4f}:{len(valid_data)/total_triple_num:.4f}:{len(test_data)/total_triple_num:.4f}\n")


        with open(related_file_save_path+'triple_train_with_owl2vec.txt', 'w') as f:
            for triple_list in train_data:
                f.write("\t".join(triple_list) + '\n')

        with open(related_file_save_path+'triple_valid_with_owl2vec.txt', 'w') as f:
            for triple_list in valid_data:
                f.write("\t".join(triple_list) + '\n')

        with open(related_file_save_path+'triple_test_with_owl2vec.txt', 'w') as f:
            for triple_list in test_data:
                f.write("\t".join(triple_list) + '\n')


    @classmethod
    def build_mtl_training_datasets_from_origin(self, args):
        if not hasattr(args, 'dataset_origin_path') or not args.dataset_origin_path:
            raise ValueError("Please provide the dataset_origin_path parameter in the config")

        related_file_save_path = args.related_file_save_path
        ontology_file_path = args.dataset_origin_path

        train_ratio = 0.7
        valid_ratio = 0.1
        test_ratio = 0.2

        random_state = getattr(args, 'random_state', 42)

        print(f"Start building dataset from ontology file: {ontology_file_path}")
        print(f"Dataset split ratio - train: {train_ratio}, valid: {valid_ratio}, test: {test_ratio}")

        full_graph = rdflib.Graph().parse(ontology_file_path)
        print(f"Successfully loaded ontology file, containing {len(full_graph)} triples")

        all_triple_lists = []
        triple_type_names = []

        subclassof_triple_list = []
        for s, p, o in full_graph:
            if isinstance(s, rdflib.term.BNode) or isinstance(p, rdflib.term.BNode) or isinstance(o, rdflib.term.BNode):
                continue
            if str(p) == str(RDFS.subClassOf):
                subclassof_triple_list.append([str(s), str(p), str(o)])

        if subclassof_triple_list:
            all_triple_lists.append(subclassof_triple_list)
            triple_type_names.append("subClassOf")
            print(f"Found {len(subclassof_triple_list)} subClassOf triples")

        class_membership_triple_list = []
        for s, p, o in full_graph:
            if isinstance(s, rdflib.term.BNode) or isinstance(p, rdflib.term.BNode) or isinstance(o, rdflib.term.BNode):
                continue
            if str(p) == str(RDF.type):
                class_membership_triple_list.append([str(s), str(p), str(o)])

        if class_membership_triple_list:
            all_triple_lists.append(class_membership_triple_list)
            triple_type_names.append("class_membership")
            print(f"Found {len(class_membership_triple_list)} class membership triples")

        other_property_triple_list = []
        for s, p, o in full_graph:
            if isinstance(s, rdflib.term.BNode) or isinstance(p, rdflib.term.BNode) or isinstance(o, rdflib.term.BNode):
                continue
            pred_str = str(p)
            if pred_str not in [str(RDFS.subClassOf), str(RDF.type)]:
                other_property_triple_list.append([str(s), str(p), str(o)])

        if other_property_triple_list:
            all_triple_lists.append(other_property_triple_list)
            triple_type_names.append("other_properties")
            print(f"Found {len(other_property_triple_list)} other property triples")

        all_triples = []
        for triple_list in all_triple_lists:
            all_triples.extend(triple_list)

        if not all_triples:
            raise ValueError("No usable triples found in the ontology file")

        print(f"Collected {len(all_triples)} triples in total")

        try:
            train_data, temp_data = train_test_split(
                all_triples,
                test_size=(1-train_ratio),
                random_state=random_state,
                shuffle=True
            )
            valid_data, test_data = train_test_split(
                temp_data,
                test_size=test_ratio/(test_ratio+valid_ratio),
                random_state=random_state,
                shuffle=True
            )

            train_set = set(map(tuple, train_data))
            valid_set = set(map(tuple, valid_data))
            test_set = set(map(tuple, test_data))

            assert len(train_set & valid_set) == 0, "Overlap between train and valid sets"
            assert len(train_set & test_set) == 0, "Overlap between train and test sets"
            assert len(valid_set & test_set) == 0, "Overlap between valid and test sets"

            total_triple_num = len(train_data) + len(valid_data) + len(test_data)
            print(f"\nDataset split completed:")
            print(f"Total triples: {total_triple_num}")
            print(f"Train: {len(train_data)} ({len(train_data)/total_triple_num:.4f})")
            print(f"Valid: {len(valid_data)} ({len(valid_data)/total_triple_num:.4f})")
            print(f"Test: {len(test_data)} ({len(test_data)/total_triple_num:.4f})")
            print(f"Dataset validation passed, no overlapping data")

        except Exception as e:
            raise RuntimeError(f"Dataset split failed: {str(e)}")

        import os
        os.makedirs(related_file_save_path, exist_ok=True)

        train_file = os.path.join(related_file_save_path, 'triple_train_from_origin.txt')
        valid_file = os.path.join(related_file_save_path, 'triple_valid_from_origin.txt')
        test_file = os.path.join(related_file_save_path, 'triple_test_from_origin.txt')

        with open(train_file, 'w', encoding='utf-8') as f:
            for triple_list in train_data:
                f.write("\t".join(triple_list) + '\n')

        with open(valid_file, 'w', encoding='utf-8') as f:
            for triple_list in valid_data:
                f.write("\t".join(triple_list) + '\n')

        with open(test_file, 'w', encoding='utf-8') as f:
            for triple_list in test_data:
                f.write("\t".join(triple_list) + '\n')

        print(f"\nDataset files saved:")
        print(f"Train: {train_file}")
        print(f"Valid: {valid_file}")
        print(f"Test: {test_file}")

        stats_file = os.path.join(related_file_save_path, 'dataset_stats_from_origin.txt')
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write(f"Dataset construction statistics\n")
            f.write(f"Original ontology file: {ontology_file_path}\n")
            f.write(f"Random seed: {random_state}\n")
            f.write(f"Total triples: {total_triple_num}\n")
            f.write(f"Train: {len(train_data)} ({len(train_data)/total_triple_num:.4f})\n")
            f.write(f"Valid: {len(valid_data)} ({len(valid_data)/total_triple_num:.4f})\n")
            f.write(f"Test: {len(test_data)} ({len(test_data)/total_triple_num:.4f})\n")
            f.write(f"\nTriple type distribution:\n")
            for i, (triple_list, type_name) in enumerate(zip(all_triple_lists, triple_type_names)):
                f.write(f"{type_name}: {len(triple_list)} triples\n")

        print(f"Statistics saved: {stats_file}")
        print("Dataset construction completed!")

        return {
            'train_data': train_data,
            'valid_data': valid_data,
            'test_data': test_data,
            'stats': {
                'total': total_triple_num,
                'train_count': len(train_data),
                'valid_count': len(valid_data),
                'test_count': len(test_data),
                'triple_types': dict(zip(triple_type_names, [len(tl) for tl in all_triple_lists]))
            }
        }

    @classmethod
    def load_multi_classification_dataset(cls, dataset_dir):
        import os

        train_file = os.path.join(dataset_dir, 'train.txt')
        dev_file = os.path.join(dataset_dir, 'dev.txt')
        test_file = os.path.join(dataset_dir, 'test.txt')

        def read_classification_file(file_path):
            data = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('\t')
                        if len(parts) == 2:
                            entity, label = parts[0], parts[1]
                            data.append((entity, label))
            return data

        train_data = read_classification_file(train_file)
        dev_data = read_classification_file(dev_file)
        test_data = read_classification_file(test_file)

        all_labels = set()
        for data in [train_data, dev_data, test_data]:
            for _, label in data:
                all_labels.add(label)

        all_labels = sorted(list(all_labels))
        label2id = {label: idx for idx, label in enumerate(all_labels)}
        id2label = {idx: label for label, idx in label2id.items()}

        def convert_labels(data):
            return [(entity, label2id[label]) for entity, label in data]

        train_data_converted = convert_labels(train_data)
        dev_data_converted = convert_labels(dev_data)
        test_data_converted = convert_labels(test_data)

        print(f"Loaded multi-classification dataset:")
        print(f"  Train: {len(train_data_converted)} samples")
        print(f"  Dev: {len(dev_data_converted)} samples")
        print(f"  Test: {len(test_data_converted)} samples")
        print(f"  Classes: {len(all_labels)} ({all_labels})")

        return {
            'train_data': train_data_converted,
            'dev_data': dev_data_converted,
            'test_data': test_data_converted,
            'label2id': label2id,
            'id2label': id2label,
            'num_classes': len(all_labels)
        }

    @classmethod
    def create_entity_embedding_mapping(cls, embedding_dict):
        entity_mapping = {}

        for key in embedding_dict.keys():
            if key.startswith('http'):
                if '#' in key:
                    entity_name = key.split('#')[-1]
                elif '/' in key:
                    entity_name = key.split('/')[-1]
                else:
                    entity_name = key

                entity_mapping[entity_name] = key
                entity_mapping[entity_name.lower()] = key
            else:
                entity_mapping[key] = key
                entity_mapping[key.lower()] = key

        print(f"Created entity mapping with {len(entity_mapping)} entries")
        return entity_mapping
