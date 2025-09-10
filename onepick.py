import os
import re
import json
import numpy as np
import pandas as pd
import torch
import faiss
import streamlit as st
import google.generativeai as genai
from transformers import AutoTokenizer, AutoModel
from geopy.distance import geodesic
from streamlit_javascript import st_javascript  # streamlit_javascript 패키지 사용

# ----------------------------
# 1. 경로 및 API 키 설정
# ----------------------------

# 데이터 파일 경로 설정
data_path = '빅콘/업종_업데이트_제주.csv'  # 업로드한 파일 경로
module_path = './modules'

# Google Generative AI 설정
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("Google API 키가 설정되지 않았습니다.")
else:
    genai.configure(api_key=GOOGLE_API_KEY)

# Kakao API Key 설정
kakao_api_key = st.secrets.get("KAKAO_API_KEY")
if not kakao_api_key:
    st.error("Kakao API 키가 설정되지 않았습니다.")

# ----------------------------
# 2. Streamlit 페이지 설정 및 세션 상태 초기화
# ----------------------------

# 페이지 설정
st.set_page_config(page_title="🍊참신한 맛집 추천!", layout="wide")

# 제주시청의 위도와 경도로 초기화
JEJU_CITY_HALL_LOCATION = (33.4996, 126.5312)

# 세션 상태 초기화
if 'messages' not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "안녕하세요! 어떤 식당을 찾으시나요?"}]
if 'recommended_restaurants' not in st.session_state:
    st.session_state.recommended_restaurants = []
if 'user_location' not in st.session_state:
    st.session_state.user_location = JEJU_CITY_HALL_LOCATION  # 제주시청을 기본 위치로 설정
if 'radius_km' not in st.session_state:
    st.session_state.radius_km = 5  # 기본 반경 설정
if 'entire_island' not in st.session_state:
    st.session_state.entire_island = False  # 기본 검색 반경 설정
if 'desired_k' not in st.session_state:
    st.session_state.desired_k = 5  # 기본 추천 개수 설정
if 'time' not in st.session_state:
    st.session_state.time = "아침"
if 'local_choice' not in st.session_state:
    st.session_state.local_choice = '제주도민 맛집'
if 'age_group' not in st.session_state:
    st.session_state.age_group = '20대'
if 'food_category' not in st.session_state:
    st.session_state.food_category = '전체'

# 채팅 기록 초기화 함수
def clear_chat_history():
    st.session_state.messages = [{"role": "assistant", "content": "안녕하세요! 어떤 식당을 찾으시나요?"}]
    st.session_state.recommended_restaurants = []
    st.session_state.user_location = JEJU_CITY_HALL_LOCATION  # 사용자 위치를 제주시청으로 재설정

# 필터 변경 시 추천 목록 초기화를 위한 함수
def reset_recommendations():
    st.session_state.recommended_restaurants = []

# ----------------------------
# 3. 데이터 로드 및 정제
# ----------------------------

@st.cache_data
def load_and_clean_data(path):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        st.error(f"{path} 파일을 찾을 수 없습니다.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"데이터 로드 중 오류 발생: {e}")
        return pd.DataFrame()
    
    # 데이터 정제: '위도'와 '경도'를 숫자형으로 변환하고 누락된 값 제거
    df['위도'] = pd.to_numeric(df['위도'], errors='coerce')
    df['경도'] = pd.to_numeric(df['경도'], errors='coerce')
    df = df.dropna(subset=['위도', '경도'])
    # '가맹점명'의 앞뒤 공백 제거
    df['가맹점명'] = df['가맹점명'].str.strip()
    return df

df = load_and_clean_data(data_path)

# ----------------------------
# 4. 디바이스 설정 및 모델 로드
# ----------------------------

# 디바이스 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# Hugging Face의 사전 학습된 임베딩 모델과 토크나이저 로드
embedding_model_name = "jhgan/ko-sroberta-multitask"
try:
    tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
    embedding_model = AutoModel.from_pretrained(embedding_model_name).to(device)  # 모델을 GPU로 로드
except Exception as e:
    st.error(f"모델 로드 중 오류 발생: {e}")

# Google Generative AI 모델 로드
try:
    model = genai.GenerativeModel("gemini-1.5-flash")
except Exception as e:
    st.error(f"Google Generative AI 모델 로드 중 오류 발생: {e}")

def embed_text(text):
    try:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            model_output = embedding_model(**inputs)
        embeddings = model_output.last_hidden_state.mean(dim=1)
        return embeddings.squeeze().cpu().numpy()
    except Exception as e:
        st.error(f"텍스트 임베딩 중 오류 발생: {e}")
        return np.array([])

# ----------------------------
# 5. FAISS 인덱스 관련 함수 정의
# ----------------------------

# FAISS 인덱스 생성 및 저장 함수
def save_faiss_index(embeddings, index_path=os.path.join(module_path, 'faiss_index.index')):
    if not os.path.exists(module_path):
        os.makedirs(module_path)
    index = faiss.IndexFlatL2(embeddings.shape[1])  # L2 거리 기반 인덱스 생성
    index.add(embeddings)  # 임베딩 추가
    faiss.write_index(index, index_path)

# FAISS 인덱스 로드 함수
def load_faiss_index(index_path=os.path.join(module_path, 'faiss_index.index')):
    if os.path.exists(index_path):
        index = faiss.read_index(index_path)
        return index
    else:
        st.error(f"{index_path} 파일이 존재하지 않습니다.")
        return None

# 임베딩 로드 및 FAISS 인덱스 저장
try:
    embeddings = np.load(os.path.join(module_path, 'embeddings_array_file.npy'))
    save_faiss_index(embeddings)  # FAISS 인덱스 저장
except FileNotFoundError:
    st.error("임베딩 파일을 찾을 수 없습니다.")
except Exception as e:
    st.error(f"임베딩 로드 또는 저장 중 오류 발생: {e}")

# ----------------------------
# 6. 필터링 함수 정의
# ----------------------------

def filter_by_location_and_category(df, fixed_loc, radius_km=50, category='전체'):
    if fixed_loc is None:
        if category != '전체':
            df = df[df['업종'].str.contains(category, na=False)].reset_index(drop=True)
        return df  # 고정된 위치가 없으면 필터링하지 않음
    
    # 카테고리가 '전체'가 아닐 경우 부분 매칭
    if category != '전체':
        df = df[df['업종'].str.contains(category, na=False)].reset_index(drop=True)

    # 거리 계산 후 필터링
    distances = df.apply(lambda row: geodesic(fixed_loc, (row['위도'], row['경도'])).km, axis=1)
    filtered_df = df[distances <= radius_km].reset_index(drop=True)
    return filtered_df

# ----------------------------
# 7. 숫자 추출 함수 정의
# ----------------------------

def extract_number_from_text(text):
    """
    텍스트에서 숫자를 추출합니다.
    한국어 숫자(예: '세', '세 군데')와 아라비아 숫자(예: '3군데')를 처리합니다.
    """
    # 한국어 숫자와 아라비아 숫자 매핑
    korean_numbers = {
        '열두': 12,
        '열한': 11,
        '열': 10,
        '십': 10,
        '아홉': 9,
        '구': 9,
        '여덟': 8,
        '팔': 8,
        '일곱': 7,
        '칠': 7,
        '여섯': 6,
        '육': 6,
        '다섯': 5,
        '오': 5,
        '네': 4,
        '사': 4,
        '셋': 3,
        '삼': 3,
        '둘': 2,
        '이': 2,
        '하나': 1,
        '일': 1
    }

    # 아라비아 숫자 추출
    arabic_numbers = re.findall(r'\d+', text)
    if arabic_numbers:
        return int(arabic_numbers[0])

    # 한국어 숫자 추출 (가장 긴 매칭 우선)
    sorted_korean_numbers = sorted(korean_numbers.keys(), key=lambda x: len(x), reverse=True)
    for korean_num in sorted_korean_numbers:
        if korean_num in text:
            return korean_numbers[korean_num]

    # 숫자를 찾지 못한 경우 기본값 반환
    return 5  # 기본 추천 개수

# ----------------------------
# 8. 검색 함수 정의
# ----------------------------

def generate_response_with_faiss(question, filtered_df, model, embed_text, time, local_choice, age_group, k=5):
    if filtered_df.empty:
        return "현재 필터에 맞는 음식점이 없습니다.", []
    
    # 추천 개수 제한
    k = min(k, len(filtered_df))
    
    # 해당 filtered_df에 대한 임베딩 추출
    try:
        all_embeddings = np.load(os.path.join(module_path, 'embeddings_array_file.npy'))
        # 필터링된 df의 인덱스에 해당하는 임베딩 선택
        filtered_embeddings = all_embeddings[filtered_df.index.values]
    except Exception as e:
        return f"임베딩 로드 중 오류 발생: {e}", []
    
    # FAISS 인덱스 생성 (필터링된 임베딩으로)
    try:
        index = faiss.IndexFlatL2(filtered_embeddings.shape[1])
        index.add(filtered_embeddings)
    except Exception as e:
        return f"FAISS 인덱스 생성 중 오류 발생: {e}", []
    
    # 쿼리 임베딩 생성
    try:
        query_embedding = embed_text(question).reshape(1, -1).astype('float32')
    except Exception as e:
        return f"쿼리 임베딩 생성 중 오류 발생: {e}", []
    
    # FAISS 검색
    try:
        distances, indices = index.search(query_embedding, k)
    except Exception as e:
        return f"FAISS 검색 중 오류 발생: {e}", []
    
    # 유효한 인덱스 추출
    valid_indices = [i for i in indices[0] if i < len(filtered_df)]
    if not valid_indices:
        return "질문과 일치하는 가게를 찾을 수 없습니다.", []
    
    recommended_df = filtered_df.iloc[valid_indices].copy().reset_index(drop=True)
    reference_info = ""
    recommended_restaurant_names = []
    for idx, row in recommended_df.iterrows():
        reference_info += f"{row['가맹점명']} ({row['업종']})\n"
        recommended_restaurant_names.append(row['가맹점명'])
    
    # 프롬프트 수정
    prompt_text = f"""
    질문: {question}
    특히 {local_choice}을 선호하며, {time} 시간대에 방문할 예정입니다. 나이대는 {age_group}입니다.

    아래는 추천 가능한 맛집 목록입니다:
    {reference_info}

    위의 정보들을 바탕으로 사용자에게 {k}개의 맛집을 추천해주세요. 추천 이유도 함께 작성해주세요.
    응답:
    """

    try:
        response = model.generate_content(prompt_text)
        if response is None:
            return "응답을 생성하지 못했습니다.", recommended_restaurant_names
        # 응답 처리: response가 dict 또는 객체일 수 있으므로 안전하게 처리
        if isinstance(response, dict) and 'text' in response:
            return response['text'], recommended_restaurant_names
        elif hasattr(response, 'text'):
            return response.text, recommended_restaurant_names
        elif isinstance(response, str):
            return response, recommended_restaurant_names
        else:
            return "응답 형식을 이해하지 못했습니다.", recommended_restaurant_names
    except Exception as e:
        return f"응답 생성 중 오류가 발생했습니다: {e}", []

# ----------------------------
# 9. Streamlit 사이드바 설정 (확인 버튼 제거)
# ----------------------------

with st.sidebar:
    st.title("🍊참신한 맛집 추천!")
    st.subheader("📍 내 현재 위치 설정하기")
    st.write("아래 버튼을 클릭하여 현재 위치를 설정하세요.")

    # '내 현재 위치' 버튼 클릭 시 위치 요청
    if st.button("내 현재 위치"):
        location = st_javascript(
            """
            async () => {
                try {
                    const position = await new Promise((resolve, reject) => {
                        navigator.geolocation.getCurrentPosition(resolve, reject);
                    });
                    return {lat: position.coords.latitude, lon: position.coords.longitude};
                } catch (error) {
                    return {error: error.message};
                }
            }
            """,
            key="get_location"
        )
        if location:
            if 'error' in location:
                st.error(f"위치 정보를 가져오는 데 실패했습니다: {location['error']}")
            else:
                user_lat = location['lat']
                user_lon = location['lon']

                # 위치 설정
                st.session_state.user_location = (user_lat, user_lon)
                reset_recommendations()
                st.success(f"선택된 위치: 위도 {user_lat}, 경도 {user_lon}")
        else:
            st.error("위치 정보를 가져오는 데 실패했습니다.")

    st.write("---")
    st.subheader("필터 설정")

    # 시간대 선택 박스
    time = st.selectbox(
        "시간대를 선택하세요",
        ["아침", "점심", "저녁", "밤"],
        key="time",
        on_change=reset_recommendations
    )

    # 맛집 유형 선택 라디오 버튼
    local_choice = st.radio(
        "사용자 유형을 선택하세요",
        ('제주도민 맛집', '관광객 맛집'),
        key="local_choice",
        on_change=reset_recommendations
    )

    # 나이대 선택 박스
    age_group = st.selectbox(
        "나이대를 선택하세요",
        ['10대', '20대', '30대', '40대', '50대', '60대', '70대 이상'],
        key="age_group",
        on_change=reset_recommendations
    )

    # 음식 종류 선택 박스에 "전체" 옵션 추가
    food_category = st.selectbox(
        "음식 종류를 선택하세요",
        ['전체', '한식', '중식', '일식', '양식', '패스트푸드', '아시안/세계요리', '맥주/요리주점', '카페/디저트'],
        key="food_category",
        on_change=reset_recommendations
    )

    st.write("")

    # 검색 반경 조절 슬라이더 또는 전체 제주도 선택
    st.subheader("검색 반경 선택")
    entire_island = st.checkbox("제주도 전체 표시", key="entire_island", on_change=reset_recommendations)
    if not entire_island:
        radius_km = st.slider(
            "반경 (km)",
            min_value=1,
            max_value=50,
            value=st.session_state.radius_km,
            key="radius_km",
            on_change=reset_recommendations
        )
    else:
        st.write("검색 반경: 제주도 전체 (50km)")
        radius_km = 50  # 전체 제주도 반경

    # 추천 개수 설정 슬라이더 추가
    st.subheader("추천 개수 선택")
    desired_k = st.slider(
        "추천 개수",
        min_value=1,
        max_value=20,
        value=st.session_state.desired_k,
        key="desired_k",
        on_change=reset_recommendations  # 추천 개수가 변경되면 추천 목록 초기화
    )

    # 채팅 기록 초기화 버튼
    st.button('채팅 기록 초기화', on_click=clear_chat_history)

# ----------------------------
# 10. 메인 페이지 내용
# ----------------------------

st.title("혼저 옵서예!👋")
st.subheader("맛난 밥집 추천해드릴게예")
st.write("#흑돼지 #갈치조림 #옥돔구이 #고사리해장국 #전복뚝배기 #한치물회 #빙떡 #오메기떡..🤤")

# ----------------------------
# 11. 챗봇 메시지 표시
# ----------------------------

# 채팅 메시지 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# ----------------------------
# 12. 사용자 입력 처리
# ----------------------------

# 사용자 입력 받기
prompt = st.chat_input("챗봇에게 질문을 입력하세요:")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # 마지막 메시지가 assistant가 아닐 경우 새로운 응답 생성
    if st.session_state.messages[-1]["role"] != "assistant":
        with st.chat_message("assistant"):
            with st.spinner("생각 중..."):
                # 추천 개수 추출 (슬라이더에서 이미 설정됨)
                desired_k_input = st.session_state.desired_k

                # 현재 검색 반경 설정
                current_radius_km = 50 if st.session_state.entire_island else st.session_state.radius_km

                # 필터링된 데이터 정의
                if st.session_state.recommended_restaurants:
                    # 이미 추천된 음식점이 있는 경우
                    recommended = st.session_state.recommended_restaurants[:desired_k_input]
                    current_filtered_df = df[df['가맹점명'].isin(recommended)].reset_index(drop=True)
                else:
                    # 추천이 아직 생성되지 않은 경우
                    current_filtered_df = filter_by_location_and_category(
                        df,
                        st.session_state.user_location,  # 사용자 위치 사용 또는 None
                        radius_km=current_radius_km,
                        category=food_category
                    )

                # 추천 개수가 데이터셋 내의 가게 수를 초과하지 않도록 제한
                available_k = min(desired_k_input, len(current_filtered_df))
                if desired_k_input > available_k:
                    st.write(f"현재 선택된 조건에 맞는 음식점이 {available_k}곳 있습니다. 요청하신 개수로는 부족하여 최대 {available_k}개를 추천드립니다.")

                # 추천 생성
                response_text, recommended_restaurants = generate_response_with_faiss(
                    prompt, current_filtered_df, model, embed_text, st.session_state.time, st.session_state.local_choice, st.session_state.age_group, k=available_k
                )

                # 추천된 음식점 목록이 있는지 확인하고 세션 상태에 저장
                if recommended_restaurants:
                    # 추천 개수에 맞춰 제한
                    recommended_restaurants = recommended_restaurants[:available_k]
                    
                    # 추천된 음식점이 데이터프레임에 존재하는지 확인
                    valid_recommended = df[df['가맹점명'].isin(recommended_restaurants)]['가맹점명'].tolist()
                    if valid_recommended:
                        st.session_state.recommended_restaurants = valid_recommended
                        # 추천 목록 출력
                        st.write(f"추천된 음식점: {valid_recommended}")
                    else:
                        st.session_state.recommended_restaurants = []
                        st.write("챗봇이 추천한 음식점이 데이터에 존재하지 않습니다.")

                full_response = response_text  # 응답 텍스트 저장
                st.write(full_response)  # 응답을 바로 출력
        st.session_state.messages.append({"role": "assistant", "content": full_response})

# ----------------------------
# 13. 지도 생성 로직 (카카오 맵 사용)
# ----------------------------

# 필터링된 데이터 정의
if st.session_state.recommended_restaurants:
    # 추천 개수에 맞춰 제한
    recommended = st.session_state.recommended_restaurants[:st.session_state.desired_k]
    current_filtered_df = df[df['가맹점명'].isin(recommended)].reset_index(drop=True)
    locations_json = json.dumps(current_filtered_df[['가맹점명', '위도', '경도', '업종']].to_dict(orient='records'), ensure_ascii=False)
else:
    # 추천이 아직 생성되지 않았으므로 마커를 표시하지 않음
    locations_json = "[]"

# 사용자 위치 설정
if st.session_state.user_location:
    user_lat, user_lon = st.session_state.user_location
else:
    user_lat, user_lon = JEJU_CITY_HALL_LOCATION  # 기본 위치 사용

# 카카오 지도 HTML 생성
kakao_map_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Kakao 지도</title>
    <script type="text/javascript" src="https://dapi.kakao.com/v2/maps/sdk.js?appkey={kakao_api_key}"></script>
</head>
<body>
    <div id="map" style="width:100%;height:500px;"></div>
    <script>
        var container = document.getElementById('map'); 
        var options = {{
            center: new kakao.maps.LatLng({user_lat}, {user_lon}),
            level: 7
        }};
        var map = new kakao.maps.Map(container, options);
        
        // 맛집 마커 추가
        var locations = {locations_json};
        locations.forEach(function(location) {{
            var marker = new kakao.maps.Marker({{
                map: map,
                position: new kakao.maps.LatLng(location['위도'], location['경도']),
                title: location['가맹점명']
            }});
            
            // 정보 창 생성
            var infowindow = new kakao.maps.InfoWindow({{
                content: `<div style="padding:5px;">${{location['가맹점명']}} ({{location['업종']}})</div>`
            }});
            
            // 마커 클릭 이벤트 추가
            kakao.maps.event.addListener(marker, 'click', function() {{
                infowindow.open(map, marker);
            }});
        }});
        
        // 사용자 위치 마커 추가 (빨간색)
        var userMarkerData = {json.dumps({
            "가맹점명": "내 위치",
            "위도": user_lat,
            "경도": user_lon,
            "업종": "내 위치"
        }, ensure_ascii=False)};
        if (userMarkerData['가맹점명'] !== undefined) {{
            var userMarker = new kakao.maps.Marker({{
                map: map,
                position: new kakao.maps.LatLng(userMarkerData['위도'], userMarkerData['경도']),
                title: userMarkerData['가맹점명'],
                image: new kakao.maps.MarkerImage(
                    "https://t1.daumcdn.net/localimg/localimages/07/mapapidoc/marker_red.png", 
                    new kakao.maps.Size(24, 35)
                )
            }});
            
            // 정보 창 생성
            var userInfowindow = new kakao.maps.InfoWindow({{
                content: `<div style="padding:5px;">${{userMarkerData['가맹점명']}}</div>`
            }});
            
            // 마커 클릭 이벤트 추가
            kakao.maps.event.addListener(userMarker, 'click', function() {{
                userInfowindow.open(map, userMarker);
            }});
        }}
    </script>
</body>
</html>
"""

try:
    st.components.v1.html(kakao_map_html, height=500)
except Exception as e:
    st.error(f"지도 생성 중 오류 발생: {e}")

# 추천 개수 메시지
if st.session_state.recommended_restaurants:
    if current_filtered_df.empty:
        st.write("추천된 음식점이 없습니다.")
    else:
        st.write(f"챗봇이 추천한 {len(current_filtered_df)}개의 맛집을 찾았습니다.")
else:
    st.write("질문을 통해 추천을 받아보세요!")
