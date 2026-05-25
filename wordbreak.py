from pythainlp.util import dict_trie
from pythainlp.tokenize import Tokenizer
from pythainlp.corpus.common import thai_words
import re
from bs4 import BeautifulSoup

class custom_wordbreak:
    def __init__(self,dic_path,break_engine):
        self.dic_path = dic_path
        self.break_engine = break_engine
        self.custom_words_list = None
        self.trie_dic = None
        self.Tokenizer = None

    def load_dic(self):
        f = open(self.dic_path,'r',encoding='utf-8-sig')
        custom_words_list = set(f.read().split('\n'))
        f.close()
        self.custom_words_list = custom_words_list

    def dic2trie(self):
        self.trie_dic = dict_trie(dict_source=self.custom_words_list)

    def tokenizer(self):
        self.Tokenizer = Tokenizer(custom_dict=self.trie_dic, engine=self.break_engine)

    def build_engine(self):
        self.load_dic()
        self.dic2trie()
        self.tokenizer()

    def word_break(self,text):
        clean_txt = re.sub(r'https?:\/\/', ' ', text)
        clean_txt = re.sub(r'www.', ' ', clean_txt)
        clean_txt = re.sub(r'.com', ' ', clean_txt)
        clean_txt = re.sub(r'bit.ly\S+', ' ', clean_txt)
        clean_txt = re.sub(r':', ' ', clean_txt)
        clean_txt = self.Tokenizer.word_tokenize(self.clean_text(clean_txt))
        clean_txt = ' '.join([w for w in clean_txt if w != ' ' and (b'\xe0\xb8\xae' >=w.encode('utf-8') or w.encode('utf-8') >= b'\xE0\xB9\x80') and w != '.' and w != '' and len(w)>1 and not str(w).isnumeric()])
        return self.remove_emojis(clean_txt)

    def clean_text(self,text):
        return BeautifulSoup(text,'html.parser').text.replace('...','').replace('..','').replace('\r','').replace('\n','').replace('\t','').replace('  ','').lower()
    
    def remove_emojis(self,data):
        emoj = re.compile("["
            u"\U0001F600-\U0001F64F"  
            u"\U0001F300-\U0001F5FF"  
            u"\U0001F680-\U0001F6FF"  
            u"\U0001F1E0-\U0001F1FF"  
            u"\U00002500-\U00002BEF"  
            u"\U00002702-\U000027B0"
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            u"\U0001f926-\U0001f937"
            u"\U00010000-\U0010ffff"
            u"\u2640-\u2642" 
            u"\u2600-\u2B55"
            u"\u200d"
            u"\u23cf"
            u"\u23e9"
            u"\u231a"
            u"\ufe0f"  
            u"\u3030"
            "]+", re.UNICODE)
        return re.sub(emoj, '', data)