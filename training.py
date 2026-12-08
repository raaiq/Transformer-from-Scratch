from transformer import Transformer
from datasets import load_dataset, load_from_disk
from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors, decoders
from tokenizers.models import WordLevel, WordPiece
from tokenizers.trainers import WordLevelTrainer, WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split, Dataset
from torch.optim.lr_scheduler import LambdaLR

# tokenizer =Tokenizer(WordLevel(unk_token="[UNK]"))
# tokenizer.pre_tokenizer = Whitespace()
# trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"])

vocab_size = 32000
# TODO: Try with seperate vocabulary for english and french
class DataProcessing:
    dataset_dir = "./saved_dataset"
    def __init__(self, config:dict):
        self.config = config
        try:
            self.dataset = load_from_disk(self.dataset_dir)
        except FileNotFoundError as e :
            print(f"Unable to find dataset on disk, downloading from HuggingFace  ...")
            self.dataset = load_dataset('Helsinki-NLP/opus_books',f'{config["lang_src"]}-{config["lang_tgt"]}', split="train")
            self.dataset.save_to_disk(self.dataset_dir)
        self.tokenizer = self.init_tokenizer()

    def traverse_sentences(self):
        for row in self.dataset:
            yield row["translation"][self.config["lang_src"]]
            yield row["translation"][self.config["lang_tgt"]]

    def init_tokenizer(self):
        tokenizer_path = Path(f"tokenizer_{self.config["lang_src"]}-{self.config["lang_tgt"]}.json")
        tokenizer_loaded = False

        if tokenizer_path.exists():
            try:
                # If Tokenizer.from_file() throws an error, would tokenizer be assigned to None?
                tokenizer = Tokenizer.from_file(str(tokenizer_path))
                tokenizer_loaded = True
            except Exception as e:
                print(f"Error loading tokenizer from file: {e}")
                pass
        if not tokenizer_loaded:
            # initiate tokenizer

            # TODO: Change this to byte-level tokenization and see how it affects model performance 
            tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            tokenizer.normalizer = normalizers.BertNormalizer(clean_text=True, 
                                                              handle_chinese_chars=False,
                                                              strip_accents=False,
                                                              lowercase=True)
            # tokenizer.post_processor = processors.TemplateProcessing(
            #     single = "[SOS] $A [EOS]",
            #     special_tokens=[("[SOS]", 2), ("[EOS]", 3)]
            # )
            tokenizer.decoder = decoders.WordPiece()

            trainer = WordPieceTrainer(vocab_size=vocab_size,
                                       special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"])
            tokenizer.train_from_iterator(
                self.traverse_sentences(),
                trainer=trainer)
            tokenizer.save(str(tokenizer_path))
        return tokenizer
    
    def get_dataloaders(self):
        # Split the data into train and val
        train_ds_size = int(0.9* len(self.dataset))
        val_ds_size = len(self.dataset) - train_ds_size

        train_datasource, val_datasource = random_split(self.dataset, [train_ds_size, val_ds_size])

        # Instantiate TranslateDataset for train and val
        train_ds = TranslateDataset(train_datasource, self.tokenizer, self.tokenizer, self.config)
        val_ds = TranslateDataset(val_datasource, self.tokenizer, self.tokenizer, self.config)

        # Instantiate the Dataloaders
        train_dataloader = DataLoader(train_ds, batch_size=self.config["batch_size"], shuffle=True)
        val_dataloader = DataLoader(val_ds, batch_size=1, shuffle= False)

        return train_dataloader, val_dataloader



class TranslateDataset(Dataset):
    def __init__(self, dataset, tokenizer_src, tokenizer_tgt, config):
        super().__init__()
        self.dataset = dataset
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.lang_src = config['lang_src']
        self.lang_tgt = config['lang_src']
        self.seq_len = config['seq_len']

        self.sos_token = torch.tensor(
            [tokenizer_src.token_to_id("[SOS]")], dtype = torch.int64
        )

        self.eos_token = torch.tensor(
                    [tokenizer_src.token_to_id("[EOS]")], dtype = torch.int64
                )

        self.pad_token = torch.tensor(
                    [tokenizer_src.token_to_id("[PAD]")], dtype = torch.int64
                )

        self.decoder_default_mask = torch.tril(
            torch.ones(1,self.seq_len, self.seq_len)).type(torch.int)

    def __getitem__(self, index):
        input_pair = self.dataset[index]
        src_text = input_pair['translation'][self.lang_src]
        tgt_text = input_pair["translation"][self.lang_tgt]

        token_dtype = torch.int64
        # Word to int
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        enc_input_tokens = torch.tensor(enc_input_tokens, dtype = token_dtype)
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids
        dec_input_tokens = torch.tensor(dec_input_tokens, dtype = token_dtype)

        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        enc_padding_tokens = torch.tensor(
            [self.pad_token] * enc_num_padding_tokens , dtype= token_dtype
        )
        dec_padding_tokens = torch.tensor(
            [self.pad_token] * dec_num_padding_tokens, dtype= token_dtype
        )

        # Both SOS and EOS Tokens are needed
        encoder_input = torch.cat(
            [self.sos_token, enc_input_tokens, self.eos_token, enc_padding_tokens], dim =0 
        )

        # EOS Token is not needed (because EOS is last token and input is always 1 less than last?)
        decoder_input = torch.cat(
            [self.sos_token, dec_input_tokens, dec_padding_tokens], dim=0
        )

        # SOS is not needed
        target_label = torch.cat(
           [dec_input_tokens, self.eos_token, dec_padding_tokens], dim=0 
        )

    
        # Convert the token id's into a 1 hot encoded vector
        hot_dec_input = torch.zeros(size=(self.seq_len,vocab_size), dtype= token_dtype)
        target_label_indices = torch.arange(0,self.seq_len, dtype= token_dtype)
        hot_dec_input[target_label_indices,target_label] = 1
        hot_dec_input = hot_dec_input.to(torch.float)

        src_mask = (encoder_input != self.pad_token).int().view(1, 1, -1)
        tgt_mask = (decoder_input != self.pad_token).int().view(1,1,-1) & self.decoder_default_mask

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "src_mask": src_mask,
            "tgt_mask": tgt_mask,
            "target_label": hot_dec_input
        }

    def __len__(self):
        return len(self.dataset)

    
config = {
    "batch_size": 12,
    "seq_len": 500,
    "lang_src": "en",
    "lang_tgt": "fr"
}


# Constants
consts= {"seq_len" : 500,
         "d_model" : 256,
         "no_of_dec_blocks" : 4, # for encoder and decoder (i.e 6 layers for each block)
         "no_of_enc_blocks" : 4,
         "head" : 8,
         "d_ff" : 2048,
         "dropout" : 0.1,
         "warmup_steps" : 800,
         "NOAM_fac": 0.5 # TODO: Not sure if this should be 1 or 0.5?
         }

dp = DataProcessing(config=config)
train_dataloader, val_dataloader = dp.get_dataloaders()

print(f"Length of training dataset: {len(train_dataloader)}")

for item in val_dataloader:
    print(f"encoder_input shape : {item['encoder_input'].shape}")
    print(f"decoder_input shape : {item['decoder_input'].shape}")
    print(f"src_mask shape : {item['src_mask'].shape}")
    print(f"tgt_mask shape : {item['tgt_mask'].shape}")
    print(f"target_label shape : {item['target_label'].shape}")
    break


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Transformer(**consts, vocab_size=vocab_size, shared_vocab=True).to(device)
# Ignore the pad token when calculating softmax
criterion = CrossEntropyLoss(label_smoothing= 0.1)

optimizer = AdamW(model.parameters(),
                  lr=1,
                  betas=(.9, .98),
                  eps=1e-9,
                  weight_decay=0.01)



scheduler = LambdaLR(optimizer,
                     lr_lambda= 
                     lambda step_num: consts["NOAM_fac"]*consts["d_model"]**(-0.5)*min((step_num+1)**-0.5,(step_num+1)*consts["warmup_steps"]**-1.5))


def train():
    model.train()
    train_data_len = len(train_dataloader)
    for batch_idx, train_data in enumerate(train_dataloader):
        train_data["src"] = train_data["encoder_input"].to(device)
        train_data["tgt"] = train_data["decoder_input"].to(device)
        train_data["src_mask"] = train_data["src_mask"].to(device)
        train_data["tgt_mask"] = train_data["tgt_mask"].to(device)
        train_data["target_label"] = train_data["target_label"].to(device)
        
        optimizer.zero_grad()
        output = model(**train_data)
        # TODO: Do label smoothing?
        loss = criterion(output, train_data["target_label"])
        loss.backward()
        optimizer.step()
        scheduler.step()
        steps_done = batch_idx+1
        if  steps_done % (int(train_data_len/10)) == 0:
            print(f"At training step:{steps_done} out of {train_data_len}")
            print(f"Current training loss is: {loss.item()}")

for _ in range(1,5):    
    train()

torch.save(model.state_dict(), "model_wieghts.pth")