import os
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
import faiss

# 경로 설정
data_path = 'F_Jeju .csv'  # 업로드한 파일 경로
module_path = './modules'

# CSV 파일 로드
df = pd.read_csv(os.path.join(data_path))

# 최신 기준월 데이터만 가져오기
df = df[df['기준월'] == df['기준월'].max()].reset_index(drop=True)

# FAISS 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# Hugging Face의 사전 학습된 임베딩 모델과 토크나이저 로드
model_name = "jhgan/ko-sroberta-multitask"
tokenizer = AutoTokenizer.from_pretrained(model_name)
embedding_model = AutoModel.from_pretrained(model_name).to(device)

# 텍스트 임베딩 함수
def embed_text(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True).to(device)
    with torch.no_grad():
        embeddings = embedding_model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings.squeeze().cpu().numpy()

# FAISS 인덱스 로드 함수
def load_faiss_index(index_path=os.path.join(module_path, 'faiss_index.index')):
    if os.path.exists(index_path):
        # 인덱스 파일에서 로드
        index = faiss.read_index(index_path)
        print(f"FAISS 인덱스가 {index_path}에서 로드되었습니다.")
        return index
    else:
        raise FileNotFoundError(f"{index_path} 파일이 존재하지 않습니다.")

# 임베딩 로드
embeddings = np.load(os.path.join(module_path, 'embeddings_array_file.npy'))

def test_faiss_search(question, df, embeddings, index_path=os.path.join(module_path, 'faiss_index.index'), k=3):
    index = load_faiss_index(index_path)
    
    query_embedding = embed_text(question).reshape(1, -1)
    
    # FAISS로 검색된 결과
    distances, indices = index.search(query_embedding, k*3)

    # 검색된 인덱스와 거리 출력
    print(f"FAISS 검색된 인덱스: {indices}")
    print(f"FAISS 검색된 거리: {distances}")
    
    valid_indices = [i for i in indices[0] if i < len(df)]
    
    if not valid_indices:
        return "질문과 일치하는 유효한 가게 인덱스가 없습니다."
    
    filtered_df = df.iloc[valid_indices].copy().reset_index(drop=True)
    print(f"필터링된 데이터프레임: {filtered_df}")
    return filtered_df

# 테스트 질문
question = "제주 흑돼지 맛집"
test_faiss_search(question, df, embeddings)
