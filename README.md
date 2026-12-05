# Privacy-First PII Gateway

ML-шлюз для автоматического обнаружения и маскирования персональных данных (PII) в текстах перед отправкой в LLM.

В качестве сценария выбрана задача NER для русскоязычных PII-сущностей (ФИО, паспорт, ИНН, СНИЛС, телефон, адрес).

## Fast start

```bash
git clone https://github.com/polina-str/pii-gateway && cd pii-gateway
python3 -m venv .venv && source .venv/bin/activate
make requirements
make synthetic
make train