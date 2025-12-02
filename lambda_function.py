import os
import json
import time
from pinecone import Pinecone
from transformers import AutoModel, AutoTokenizer
import torch
from openai import OpenAI
from dotenv import load_dotenv

# ----------------- 환경 변수 설정 -----------------
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
INDEX_NAME = "kbo-rules-rag"
EMBEDDING_MODEL_NAME = "BM-K/KoSimCSE-roberta"
# 디바이스 설정: GPU/CPU 환경에 따라 변경
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu' 


# ----------------- 전역 변수 초기화 -----------------
pc = None
index = None
tokenizer = None
model = None
rules_source_map = None 
openai_client = None

def initialize():
    """Pinecone, 임베딩 모델, OpenAI 클라이언트를 초기화하는 함수"""
    global pc, index, tokenizer, model, rules_source_map, openai_client
    
    if not PINECONE_API_KEY or not OPENAI_API_KEY:
        print("❌ 필수 API 키(PINECONE 또는 OPENAI)가 환경 변수에 설정되지 않았습니다.")
        return

    # 1. Pinecone 클라이언트 초기화
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if INDEX_NAME not in existing_indexes:
            print(f"❌ Pinecone 인덱스 '{INDEX_NAME}'를 찾을 수 없습니다. 인덱스를 생성해야 합니다.")
            return

        index = pc.Index(INDEX_NAME)
        print(f"✅ Pinecone 인덱스 연결 완료: {INDEX_NAME}")
    except Exception as e:
        print(f"❌ Pinecone 초기화 오류: {e}")
        return

    # 2. 임베딩 모델 로딩
    try:
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
        model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME).to(DEVICE)
        print(f"✅ 임베딩 모델 로딩 완료: {EMBEDDING_MODEL_NAME} on {DEVICE}")
    except Exception as e:
        print(f"❌ 임베딩 모델 로딩 오류: {e}")
        return
    
    # 3. 룰북 원본 텍스트 로딩
    try:
        with open('kbo_rules_source.json', 'r', encoding='utf-8') as f:
            rules_source_map = json.load(f)
        print("✅ RAG 소스 JSON 파일 로딩 완료")
    except Exception as e:
        print(f"❌ JSON 파일 로딩 오류: {e}")
        rules_source_map = {}
        
    # 4. OpenAI 클라이언트 초기화
    try:
        openai_client = OpenAI(api_key=OPENAI_API_KEY)
        print("✅ OpenAI 클라이언트 초기화 완료")
    except Exception as e:
        print(f"❌ OpenAI 클라이언트 초기화 오류: {e}")
        return


# ----------------- get_embedding 함수 수정 -----------------
def get_embedding(text):
    """텍스트를 벡터로 변환하는 함수 (최적화된 Mean Pooling 방식)"""
    
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512).to(DEVICE)
    
    with torch.no_grad():
        model_output = model(**inputs)

    # 💡 [최종 수정]: Attention Mask를 활용한 Mean Pooling
    # 1. 은닉 상태(Last Hidden State) 가져오기
    last_hidden_state = model_output.last_hidden_state
    
    # 2. Attention Mask 가져오기 (패딩된 토큰을 제외하기 위함)
    input_mask_expanded = inputs['attention_mask'].unsqueeze(-1).expand(last_hidden_state.size()).float()
    
    # 3. 마스크를 적용한 합산
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
    
    # 4. 마스크를 적용한 토큰 개수로 나누어 평균 풀링
    sum_mask = input_mask_expanded.sum(1)
    sum_mask = torch.clamp(sum_mask, min=1e-9) # 0으로 나누는 것을 방지
    
    mean_embeddings = sum_embeddings / sum_mask
    
    # 5. [Batch Size, Dimension] -> [Dimension] 리스트로 변환
    return mean_embeddings.squeeze(0).tolist()
# --------------------------------------------------------
def generate_response(prompt, context):
    """LLM (GPT-4o-mini)을 호출하여 최종 답변을 생성하는 함수"""
    
    system_prompt = (
        "당신은 KBO 규정에 해박한 야구 전문가입니다. "
        "제공된 규정 내용을 기반으로 사용자 질문에 정확하고 친절하게 답변해주세요. "
       "규정 내용에 질문의 답이 없는 경우에는 '관련 규정 정보가 명확하지 않습니다.'라고 답변하세요. "
        "반드시 한국어로 답변해야 합니다."
    )
    
    user_message = (
        f"--- 관련 KBO 규정 ---\n{context}\n\n"
        f"--- 사용자 질문 ---\n{prompt}"
    )
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"❌ OpenAI API 호출 오류: {e}")
        return f"죄송합니다. 답변 생성 중 오류가 발생했습니다: {e}"


# ----------------- Lambda 핸들러 -----------------
def lambda_handler(event, context):
    global rules_source_map
    
    if rules_source_map is None:
        initialize()
        
    if not rules_source_map:
        return {'statusCode': 500, 'body': json.dumps({'error': '초기화 실패 (API 키 또는 파일 문제)'}, ensure_ascii=False)}
    
    try:
    # API Gateway의 Body를 처리하거나, 아니면 event의 'query'를 사용합니다.
        user_query = json.loads(event.get('body', '{}')).get('query') or event.get('query')
        if not user_query:
         # 안전을 위해 명확한 기본 쿼리를 설정하거나 에러를 발생시킬 수 있습니다.
            raise ValueError("쿼리가 입력되지 않았습니다.") 
    except Exception as e:
    # 로컬 테스트 환경에서는 이 블록이 실행되지 않도록 if __name__ == '__main__': 에서 query를 보장함
        user_query = event.get('query', '로컬 테스트 기본 쿼리')
    
    try:
        query_vector = get_embedding(user_query)

        search_results = index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )

        # 💡 [핵심 디버깅 코드] Pinecone 검색 결과 및 점수 출력
        print("\n--- Pinecone 검색 결과 (Top 5) ---")
        for i, result in enumerate(search_results['matches']):
            print(f"{i+1}. ID: {result['id']}, Score: {result['score']:.4f}, Name: {result['metadata'].get('rule_name', 'N/A')}")
        print("--------------------------------------")
        
        context_texts = []
        for result in search_results['matches']:
            rule_id = result['id']
            source_text = rules_source_map.get(rule_id, "원본 텍스트를 찾을 수 없음.")
            
            chapter = result['metadata'].get('rule_chapter', '정보 없음')
            rule_num = result['metadata'].get('rule_number', '정보 없음')
            rule_name = result['metadata'].get('rule_name', '정보 없음')
            
            context_texts.append(f"[출처: {chapter} - 제{rule_num}조 {rule_name}]\n{source_text}")
        
        full_context = "\n\n---\n\n".join(context_texts)

        final_answer = generate_response(user_query, full_context)

        return {
            'statusCode': 200,
            'body': json.dumps({'answer': final_answer, 'context': full_context}, ensure_ascii=False)
        }

    except Exception as e:
        print(f"❌ RAG 처리 오류: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': f"RAG 처리 중 오류 발생: {e}"}, ensure_ascii=False)
        }

if __name__ == '__main__':
    load_dotenv() 
    
    PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

    if PINECONE_API_KEY and OPENAI_API_KEY:
        initialize()
        if rules_source_map:
            # 💡 현재 테스트 질문
            test_event = {'query':'경기 시작 시간은 몇시야?'}
            response = lambda_handler(test_event, None)
            
            print("\n--- 테스트 응답 ---")
            
            # 응답 출력 로직
            response_body = json.loads(response['body'])
            if 'answer' in response_body:
                print("답변:", response_body['answer'])
            elif 'error' in response_body:
                print("오류:", response_body['error'])
            else:
                print("알 수 없는 응답 형식")
        else:
            print("초기화 실패로 인해 로컬 테스트를 건너뛰었습니다. 초기화 로그를 확인하세요.")
    else:
        print("로컬 테스트를 하려면 PINECONE_API_KEY 및 OPENAI_API_KEY 환경 변수가 .env 파일에 설정되어 있어야 합니다.")