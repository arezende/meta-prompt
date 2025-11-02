import csv
import openai
import google.generativeai as genai
from anthropic import Anthropic
import os

# ===============================
# Configuração dos LLMs
# ===============================
openai.api_key = "SUA_API_KEY_OPENAI"
genai.configure(api_key="SUA_API_KEY_GEMINI")
anthropic = Anthropic(api_key="SUA_API_KEY_CLAUDE")

MODEL_GERADOR = "gpt-4o-mini"
MODEL_EXECUTOR = "gemini-1.5-pro"
MODEL_JUIZ = "claude-3-opus-20240229"

META_PROMPT = """
Você é especialista em prompts acadêmicos. Reescreva a pergunta abaixo em um prompt completo, acadêmico, detalhado e com as seções: Introdução, Desenvolvimento, Exemplos e Conclusão.

Pergunta original:
{pergunta}
"""

# ===============================
# Funções dos agentes
# ===============================

def gerar_prompt_estruturado(pergunta):
    prompt = META_PROMPT.format(pergunta=pergunta)
    resposta = openai.ChatCompletion.create(
        model=MODEL_GERADOR,
        messages=[
            {"role": "system", "content": "Você é um professor universitário."},
            {"role": "user", "content": prompt}
        ]
    )
    return resposta.choices[0].message.content.strip()

def gerar_resposta_gemini(prompt_estruturado):
    resposta = genai.GenerativeModel(MODEL_EXECUTOR).generate_content(prompt_estruturado)
    return resposta.text.strip()

def avaliar_llm_juiz(original, reescrita, resposta):
    comando = f"""
Analise a original, a pergunta reescrita e a resposta como um avaliador acadêmico. 
Forneça o seguinte JSON:
{{
    "avaliacao": {{
        "nota": [1-10],
        "comentario": "texto sucinto da avaliação considerando clareza, completude, estrutura e exatidão acadêmica"
    }}
}}
Original: {original}

Reescrita: {reescrita}

Resposta: {resposta}
"""
    resp = anthropic.messages.create(
        model=MODEL_JUIZ,
        max_tokens=512,
        messages=[{"role": "user", "content": comando}]
    )
    return resp.content[0].text.strip()


# ===============================
# Pipeline I/O Experimento
# ===============================

def executar_experimento(arquivo_entrada='perguntas/perguntas.csv', arquivo_saida='resposta/resposta.csv'):
    # Certifica que a pasta de saída existe
    os.makedirs('resposta', exist_ok=True)
    
    resultados = []
    with open(arquivo_entrada, newline='', encoding='utf-8') as f:
        leitor = csv.reader(f)
        next(leitor)  # pula header se existir
        for linha in leitor:
            if not linha or not linha[0].strip():
                continue
            pergunta_origem = linha[0]
            try:
                print(f"Processando: {pergunta_origem}")
                pergunta_reescrita = gerar_prompt_estruturado(pergunta_origem)
                resposta = gerar_resposta_gemini(pergunta_reescrita)
                avaliacao = avaliar_llm_juiz(pergunta_origem, pergunta_reescrita, resposta)
                resultados.append([pergunta_origem, pergunta_reescrita, resposta, avaliacao])
            except Exception as e:
                print(f"Erro ao processar '{pergunta_origem}': {e}")
                resultados.append([pergunta_origem, "", "", f"Erro: {e}"])
    
    # Escrever arquivo CSV de saída
    with open(arquivo_saida, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(['Pergunta Original', 'Pergunta Reescrita', 'Resposta', 'Avaliação Juiz'])
        escritor.writerows(resultados)
    print(f"Arquivo gerado em {arquivo_saida}")

# ===============================
# Execução
# ===============================
if __name__ == "__main__":
    executar_experimento()
