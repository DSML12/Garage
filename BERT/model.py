###############################################################################################################################
#                                    Analyze Pretraied Model Output                                                           #
###############################################################################################################################
from transformers import BertModel, BertTokenizer

model = BertModel.from_pretrained('bert-base-uncased')
print(model)

#take a single train _data_point
trial_data_point = train['review'].values[0]
trial_data_point

input = tokenizer.encode_plus(
        trial_data_point, 
        None,
        add_special_tokens = True,
        max_length = 512
        ) 

input_ids = input['input_ids']
attention_mask = input['attention_mask']
token_type_ids = input['token_type_ids']

pad_len = 512 - len(input_ids) 
input_ids = torch.tensor(input_ids + [0]*pad_len, dtype=torch.long).unsqueeze(0)
attention_mask = torch.tensor(attention_mask + [0]*pad_len, dtype=torch.long).unsqueeze(0)
token_type_ids = torch.tensor(token_type_ids + [0]*pad_len, dtype=torch.long).unsqueeze(0)
#len(input_ids[0]), len(attention_mask[0]), len(token_type_ids[0])

model(input_ids= input_ids, attention_mask= attention_mask, token_type_ids=token_type_ids) #should return a dictionary
model(input_ids= input_ids, attention_mask= attention_mask, token_type_ids=token_type_ids)['last_hidden_state']
model(input_ids= input_ids, attention_mask= attention_mask, token_type_ids=token_type_ids)['pooler_output']

################################################################################################################################
#                                           Fine-tunned Model                                                                  #
################################################################################################################################
import torch.nn as nn
from transformers import BertModel

class BertBaseUncased(nn.Module):
    def __init__(self):
        super(BertBaseUncased, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.l1 = nn.Linear(768, 250)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.l2 = nn.Linear(250, 1)

    def forward(self, input_ids, attention_mask, token_type_ids):
        x = self.bert(input_ids = input_ids, attention_mask = attention_mask, token_type_ids = token_type_ids)['pooler_output']
        x = self.l1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.l2(x)
        return x
