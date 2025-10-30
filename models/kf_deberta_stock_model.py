import torch.nn as nn
from transformers import AutoModel

class kf_deberta_stock(nn.Module):

    def __init__(self, drop_rate=0.2, freeze_kf_deberta=True):

        super(kf_deberta_stock, self).__init__()

        self.kf_deberta = AutoModel.from_pretrained("kakaobank/kf-deberta-base")

        if freeze_kf_deberta:
            for param in self.kf_deberta.parameters():
                param.requires_grad = False
                
        self.regressor = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
            )

    def forward(self, input_ids, attention_masks, pooling_method):

        outputs = self.kf_deberta(input_ids, attention_masks)
        if pooling_method == 'cls':
            last_hidden = outputs.last_hidden_state
            cls = last_hidden[:, 0]  
            outputs = self.regressor(cls)
        elif pooling_method == 'mean':
            last_hidden = outputs.last_hidden_state
            mask = attention_masks.unsqueeze(-1)
            mean = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            outputs = self.regressor(mean)
        return outputs