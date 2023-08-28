import torch
import torch.nn as nn
import pandas as pd
import numpy as np

class CustomDatasetTrain():
    def __init__(self, folds, data, tokenizer, max_len, target=None):
        #data is a pandas dataframe and target is a numpy array
        data = data.loc[data.kfold.isin(folds)]
        self.review = data['review'].values
        #self.prompt_title = data['prompt_title'].values
        #self.prompt_text = data['prompt_text'].values
        #self.prompt_question = data['prompt_question'].values
        #self.answer = data['answer'].values
        self.target = data['sentiment'].values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        review = str(self.review[index])
        #prompt_title = self.data['prompt_title'][index]
        #prompt_text = self.data['prompt_text'][index]
        #prompt_question = self.data['prompt_question'][index]
        #answer = self.data['answer'][index]
        #[CLS] prompt_title + " " + prompt_text + " " + prompt_question [SEP] answer 
        #seq_one = str(prompt_title + " " + prompt_text + " " + prompt_question)
        #seq_two = str(answer)
        
        input = self.tokenizer.encode_plus(
            review, 
            None,
            add_special_tokens = True,
            max_length = self.max_len
        ) 

        input_ids = input['input_ids']
        attention_mask = input['attention_mask']
        token_type_ids = input['token_type_ids']

        pad_len = self.max_len - len(input_ids) 
        input_ids = input_ids + [0]*pad_len
        attention_mask = attention_mask + [0]*pad_len
        token_type_ids = token_type_ids + [0]*pad_len
        
        return {
            'input_ids' : torch.tensor(input_ids, dtype=torch.long),
            'attention_mask' : torch.tensor(attention_mask, dtype=torch.long),
            'token_type_ids' : torch.tensor(token_type_ids, dtype=torch.long),
            # for binary classification with a single output neuron
            'target' : torch.tensor(self.target[index], dtype= torch.float)
        }
