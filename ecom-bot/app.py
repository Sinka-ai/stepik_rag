#
#Решил игнорить варнинги пока - лень лезть в документацию
#

import os
import json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai.chat_models import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.schema import SystemMessage
from langchain.memory import ConversationBufferMemory
from langchain_community.callbacks.manager import get_openai_callback
import warnings
warnings.filterwarnings('ignore')
load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'data'
LOGS_DIR = BASE_DIR / 'logs'


def load_json(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


faq_data = load_json(DATA_DIR / 'faq.json')
orders_data = load_json(DATA_DIR / 'orders.json')


def build_system_prompt(faq_list, orders_dict) -> str:
    return (
        "Ты  ассистент магазина Shoply. Отвечай вежливо и очень кратко (1–2 предложения). "
        "Используй только факты из FAQ и статусы заказов. "
        "Если информации нет — прямо скажи, что не знаешь и предложи обратиться в поддержку. "
        f"FAQ: {json.dumps(faq_list, ensure_ascii=False)}. "
        f"Доступные заказы (для контекста, не раскрывай лишнего): {json.dumps(orders_dict, ensure_ascii=False)}."
    )


model_name = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
chat = ChatOpenAI(model_name=model_name, temperature=0.2)

memory = ConversationBufferMemory()
memory.chat_memory.add_message(SystemMessage(content=build_system_prompt(faq_data, orders_data)))
conversation = ConversationChain(llm=chat, memory=memory)

used_tokens_total = 0


def ensure_logs_file() -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return LOGS_DIR / f'session_{ts}.jsonl'


def write_jsonl(path: Path, obj: dict):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def humanize_order_status(oid: str, order: dict) -> str:
    status = order.get('status')
    if status == 'delivered':
        date = order.get('delivered_at', 'ранее')
        return f'Заказ {oid}: доставлен {date}.'
    if status == 'in_transit':
        eta = order.get('eta_days')
        carrier = order.get('carrier')
        eta_part = f'ETA {eta} дн.' if eta is not None else 'в пути'
        carrier_part = f', перевозчик {carrier}' if carrier else ''
        return f'Заказ {oid}: в пути, {eta_part}{carrier_part}.'
    if status == 'processing':
        note = order.get('note')
        note_part = f': {note}' if note else ''
        return f'Заказ {oid}: обрабатывается{note_part}.'
    return f'Заказ {oid}: статус недоступен.'


def handle_order_command(text: str) -> str:
    parts = text.strip().split()
    if len(parts) < 2:
        return 'Укажите номер: /order <id>'
    oid = parts[1]
    if oid not in orders_data:
        return f'Не нашли заказ с ID {oid}. Проверьте номер, пожалуйста.'
    return humanize_order_status(oid, orders_data[oid])


def chat_loop(conversation: ConversationChain):
    global used_tokens_total
    session_path = ensure_logs_file()
    write_jsonl(session_path, {"type": "meta", "event": "session_start", "model": model_name})

    while True:
        try:
            user_input = input('Напишите сообщение (или Выйти): ').strip()
        except (KeyboardInterrupt, EOFError):
            print('\nПока!')
            write_jsonl(session_path, {"type": "meta", "event": "session_end", "used_tokens_total": used_tokens_total})
            break

        if not user_input:
            continue

        if user_input == 'Выйти':
            print('Пока!')
            write_jsonl(session_path, {"type": "meta", "event": "session_end", "used_tokens_total": used_tokens_total})
            break

        write_jsonl(session_path, {"role": "user", "content": user_input})

        if user_input.lower().startswith('/order'):
            reply_text = handle_order_command(user_input)
            print(reply_text)
            write_jsonl(session_path, {"role": "assistant", "content": reply_text})
            continue

        try:
            with get_openai_callback() as cb:
                reply_text = conversation.run(user_input)
                prompt_tokens = cb.prompt_tokens
                completion_tokens = cb.completion_tokens
                total_tokens = cb.total_tokens
        except Exception as e:
            print('Ошибка при обращении к модели. Попробуйте ещё раз.')
            write_jsonl(session_path, {"type": "error", "message": str(e)})
            continue

        print(reply_text)
        write_jsonl(session_path, {"role": "assistant", "content": reply_text})
        write_jsonl(
            session_path,
            {"usage": {"prompt": prompt_tokens, "completion": completion_tokens, "total": total_tokens},
             "cumulative_total": used_tokens_total + total_tokens}
        )
        used_tokens_total += total_tokens


def main():
    print('Приветствую! Я чат-бот Shoply. Чем помочь?')
    chat_loop(conversation)


if __name__ == '__main__':
    main()
