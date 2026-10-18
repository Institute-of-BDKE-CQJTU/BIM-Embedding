import math
import random

from torch.utils.data import Dataset, Sampler


class MLMDataset(Dataset):

    def __init__(
        self,
        structured_data,
        descriptions,
        tokenizer,
        structured_max_length=64,
        description_chunk_length=96,
        description_chunk_stride=16,
    ):
        self.structured_max_length = int(structured_max_length)
        self.description_chunk_length = int(description_chunk_length)
        self.description_chunk_stride = int(description_chunk_stride)
        self.examples = []

        if self.structured_max_length <= 0:
            raise ValueError("structured_max_length must be positive")

        special_token_count = tokenizer.num_special_tokens_to_add(pair=False)
        description_content_length = (
            self.description_chunk_length - special_token_count
        )
        if description_content_length <= 0:
            raise ValueError(
                "description_chunk_length must exceed the number of special tokens"
            )
        if not 0 <= self.description_chunk_stride < description_content_length:
            raise ValueError(
                "description_chunk_stride must be between 0 and the chunk content length"
            )

        for sentence in structured_data:
            encoded = tokenizer(
                sentence,
                add_special_tokens=True,
                max_length=self.structured_max_length,
                truncation=True,
                padding=False,
                return_attention_mask=False,
                return_special_tokens_mask=True,
            )
            self.examples.append({
                "input_ids": list(encoded["input_ids"]),
                "special_tokens_mask": list(encoded["special_tokens_mask"]),
            })

        self.structured_example_count = len(self.examples)

        description_step = description_content_length - self.description_chunk_stride
        for description in descriptions:
            content_ids = tokenizer.encode(description, add_special_tokens=False)
            for start in range(0, len(content_ids), description_step):
                content_chunk = content_ids[
                    start:start + description_content_length
                ]
                if not content_chunk:
                    continue

                input_ids = tokenizer.build_inputs_with_special_tokens(
                    content_chunk
                )
                self.examples.append({
                    "input_ids": list(input_ids),
                    "special_tokens_mask": tokenizer.get_special_tokens_mask(
                        input_ids,
                        already_has_special_tokens=True,
                    ),
                })

                if start + description_content_length >= len(content_ids):
                    break

        self.description_chunk_count = (
            len(self.examples) - self.structured_example_count
        )
        self.lengths = [len(example["input_ids"]) for example in self.examples]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return {
            key: list(value)
            for key, value in self.examples[index].items()
        }


class LengthBucketBatchSampler(Sampler):

    def __init__(self, lengths, batch_size, drop_last=False, seed=0):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        indices.sort(key=lambda index: self.lengths[index])

        batches = [
            indices[start:start + self.batch_size]
            for start in range(0, len(indices), self.batch_size)
        ]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()

        rng.shuffle(batches)
        self.epoch += 1
        yield from batches
