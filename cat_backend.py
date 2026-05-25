import numbers
from pathlib import Path
import io
import re
import tarfile
import joblib
import sklearn

class category():
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        
    def load_model(self):
        self.logis_model_list = []
        self.tfvector_model_list = []
        
        logis_model_folder_path = self.model_path / "logis"
        tfvector_model_folder_path = self.model_path / "tfvector"
        
        self.logis_model_path_list = list(logis_model_folder_path.glob("*.tar.gz"))
        self.tfvector_path_list = list(tfvector_model_folder_path.glob("*.tar.gz"))
        
        for logis_model_path in self.logis_model_path_list:
            with tarfile.open(logis_model_path, "r:gz") as tar:
                member = tar.getmembers()[0]
                logis_model = joblib.load(io.BytesIO(tar.extractfile(member).read()))
            self.logis_model_list.append(logis_model)

        for tfvector_model_path in self.tfvector_path_list:
            with tarfile.open(tfvector_model_path, "r:gz") as tar:
                member = tar.getmembers()[0]
                tfvector_model = joblib.load(io.BytesIO(tar.extractfile(member).read()))
            self.tfvector_model_list.append(tfvector_model)

    def single_predict(self, word_breaked_single_text, Only_Main_Category: bool = True):
        output = []
        for i, (logis_model, tfvector_model) in enumerate(zip(self.logis_model_list, self.tfvector_model_list)):
            text_vector = tfvector_model.transform([word_breaked_single_text])
            prediction = logis_model.predict(text_vector)
            if prediction[0] == 1:
                model_name = self.logis_model_path_list[i].stem
                number_detected = re.findall(r'\d+', model_name)
                if Only_Main_Category:
                    if number_detected[0] in [result["Category"] for result in output]:
                        continue
                    result = {
                                "ModelName": model_name,
                                "Category": number_detected[0],
                            }
                else:                    
                    result = {
                                "ModelName": model_name,
                                "Category": number_detected[0],
                                "DetailCategory": number_detected[1]
                            }
                output.append(result)
        return output

    def list_predict(self, list_of_word_breaked_texts, Only_Main_Category: bool = True):
        output = []
        for word_breaked_text in list_of_word_breaked_texts:
            result = {"Text": word_breaked_text, "Predictions": self.single_predict(word_breaked_text, Only_Main_Category)}
            output.append(result)
        return output