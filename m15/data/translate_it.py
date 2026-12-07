"""Build data/tickets_it.jsonl: the 120 tickets translated into Italian.

The 100 template tickets are combinations of a few sentences, so each sentence
is translated once and the same translation is reused everywhere; order and
invoice numbers are kept. The 20 hard tickets are translated one by one,
keeping what makes them hard (negations, implied refunds, urgency without
keywords). Labels and ids are copied unchanged, so every result on the Italian
set can be compared ticket by ticket with the English one.

    python data/translate_it.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Template sentences. {n} keeps the order or invoice number of the original.
SENTENCES = {
    r'A payment of 49 EUR appears on my statement and I do not recognise it\.':
        "Sull'estratto conto compare un pagamento di 49 EUR che non riconosco.",
    r'Do you offer a discount for non-profits\?': 'Offrite uno sconto per le organizzazioni non profit?',
    r'I am requesting a full refund\.': 'Chiedo il rimborso completo.',
    r'I cannot log in and the reset email never arrives\.':
        "Non riesco ad accedere e l'email di reimpostazione non arriva mai.",
    r'I do not want a refund, I only want this resolved\.':
        'Non voglio un rimborso, voglio solo che il problema venga risolto.',
    r'I need this solved today\.': 'Mi serve una soluzione oggi stesso.',
    r'I want my money back\.': 'Rivoglio i miei soldi.',
    r'I was charged twice for order (\d+)\.': "Mi è stato addebitato due volte l'ordine {n}.",
    r'I would like a quote for 200 seats\.': 'Vorrei un preventivo per 200 postazioni.',
    r'Invoice (\d+) shows the wrong amount\.': 'La fattura {n} riporta un importo sbagliato.',
    r'No rush, whenever you have time\.': 'Nessuna fretta, quando avete tempo.',
    r'Please answer within a few hours, I travel tonight\.':
        'Rispondete entro poche ore, per favore: stasera parto.',
    r'Please just fix it\.': 'Per favore, sistematelo e basta.',
    r'Please refund the amount\.': "Per favore, rimborsatemi l'importo.",
    r'Take your time\.': 'Fate con calma.',
    r'The API has been timing out since this morning\.': "Da stamattina l'API va in timeout.",
    r'The checkout page returns a 500 error on order (\d+)\.':
        "La pagina di checkout restituisce un errore 500 sull'ordine {n}.",
    r'The mobile app crashes when I open my cart\.': "L'app mobile si blocca quando apro il carrello.",
    r'The subscription fee was taken after I cancelled\.':
        "La quota dell'abbonamento è stata addebitata dopo la disdetta.",
    r'There is no deadline on my side\.': 'Da parte mia non ci sono scadenze.',
    r'This blocks our launch tomorrow morning\.': 'Questo blocca il nostro lancio di domani mattina.',
    r'We want to upgrade our plan before the end of the month\.':
        'Vogliamo passare a un piano superiore entro la fine del mese.',
    r'What is the difference between the Pro and Team plans\?':
        'Che differenza c’è tra i piani Pro e Team?',
}

# The hand-written hard tickets, by id.
HARD = {
    100: 'Non voglio un rimborso, voglio una spiegazione del doppio addebito sull’ordine 5521. Va bene la settimana prossima.',
    101: 'Il rimborso che mi avevate promesso il mese scorso non è ancora arrivato, e domani la banca mi chiude il conto.',
    102: 'Il nostro checkout è fermo in questo momento e perdiamo vendite ogni minuto.',
    103: 'I vostri tecnici potrebbero dare un’occhiata alla dashboard lenta quando hanno un momento? Non serve nessun rimborso.',
    104: 'Ci avete fatto pagare troppo, per favore riaccreditate la differenza sulla nostra carta.',
    105: 'Ci serve un preventivo per 50 postazioni; il consiglio di amministrazione vota oggi pomeriggio.',
    106: 'Richiesta di upgrade: vorremmo il piano Team dal prossimo trimestre.',
    107: 'Grazie per l’ottimo servizio! Volevo solo avere conferma che la fattura di marzo risulta pagata.',
    108: 'L’app si blocca al momento del pagamento. Voglio annullare l’ordine e riavere i miei soldi, subito.',
    109: 'Importo sbagliato sulla fattura 88, il mio commercialista ha bisogno di quella corretta entro stasera.',
    110: 'Vorrei restituire il prodotto e ottenere un rimborso; non c’è fretta.',
    111: 'La chiave API ha smesso di funzionare durante una demo al nostro cliente tra 30 minuti.',
    112: 'Avete uno sconto per studenti? Non ho fretta.',
    113: 'Per favore annullate il mio abbonamento e rimborsate questo mese; me ne sono accorto solo oggi.',
    114: 'L’email di reimpostazione non arriva mai e resto bloccato fuori prima dell’audit di domani.',
    115: 'Mi interessa la vostra offerta enterprise, qualcuno può chiamarmi questa settimana?',
    116: 'Mi avete addebitato la carta 3 volte! Sistemate subito e rimborsatene due.',
    117: 'Il pulsante di esportazione non fa nulla dall’ultimo aggiornamento.',
    118: 'Ci serve con urgenza una modifica al contratto prima della firma alle 17.',
    119: 'Ho ricevuto un rimborso per l’ordine sbagliato; per favore correggetelo, senza fretta.',
}


def translate(text: str) -> str:
    out = []
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        for pattern, italian in SENTENCES.items():
            match = re.fullmatch(pattern, sentence)
            if match:
                out.append(italian.format(n=match.group(1)) if match.groups() else italian)
                break
        else:
            raise ValueError(f'No translation for: {sentence!r}')
    return ' '.join(out)


def main() -> None:
    items = [json.loads(line) for line in (HERE / 'tickets.jsonl').read_text().splitlines() if line.strip()]
    lines = []
    for item in items:
        text = HARD[item['id']] if item.get('hard') else translate(item['text'])
        lines.append(json.dumps({**item, 'text': text}, ensure_ascii=False))
    (HERE / 'tickets_it.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{len(lines)} tickets written to data/tickets_it.jsonl')


if __name__ == '__main__':
    main()
