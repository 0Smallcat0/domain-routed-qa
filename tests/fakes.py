"""A stand-in language model and three small invented PDFs, so that the pipeline (without
the dense index) can run without a GPU, without model weights and without any competition data."""
import re
from types import SimpleNamespace

import pymupdf
import torch

DOCS = {
    "hall.pdf": ("Design Notes for the Example Accelerator Cooling Hall", [
        "Abstract. This invented note describes the cooling hall of an example accelerator. A deuteron "
        "beam heats a lithium loop, and the neutron flux near the beam dump sets the shielding.",
        "The cooling hall of the example accelerator is 12 m long, 8 m wide and 5 m high, and it houses "
        "the lithium loop, the heat exchanger, the beam dump shielding and the main circulation pumps.",
        "Tritium released from the lithium loop is collected by a cold trap that operates at 200 degrees, "
        "because the solubility of the impurity falls quickly as the lithium temperature decreases.",
        "Neutron irradiation of the shielding is checked after every campaign of the accelerator, and the "
        "dose rate near the beam dump must fall below the limit before maintenance staff enter the hall.",
    ]),
    "sparrow.pdf": ("SparrowNet: Sparse Expert Routing for Small Language Models", [
        "Abstract. This invented paper proposes SparrowNet, a small language model that sends every "
        "token to two of sixteen experts and trains the routing with an auxiliary balance objective.",
        "SparrowNet improves accuracy on long documents because the balance objective keeps rarely used "
        "experts active during training, so that specialised vocabulary is still covered at test time.",
        "The ablation study removes the balance objective and the accuracy of SparrowNet falls by four "
        "points, while removing the second expert lowers accuracy by only one point on every benchmark.",
    ]),
    "tomato.pdf": ("Growing Tomatoes in Small Greenhouses", [
        "Abstract. This invented leaflet explains how to water, prune and harvest tomatoes in a small "
        "greenhouse, with a calendar for each month of the growing season.",
        "Water the plants in the early morning, remove side shoots every week and open the windows of the "
        "greenhouse when the afternoon temperature rises, because humid air spreads leaf mould quickly.",
    ]),
}

Q_VOLUME = "What is the volume of the cooling hall of the example accelerator?"
Q_PAPER = "Why does SparrowNet improve accuracy on long documents?"
Q_PLAIN = "Which objective keeps rarely used experts active during training, and what does removing it cost?"
Q_REFUSED = "At which temperature does the cold trap of the lithium loop operate?"
QUESTIONS = [Q_VOLUME, Q_PAPER, Q_PLAIN, Q_REFUSED]


def write_corpus(folder):
    for name, (title, paragraphs) in DOCS.items():
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox((50, 50, 550, 110), title, fontsize=18)
        y = 130
        for text in paragraphs:
            page.insert_textbox((50, y, 550, y + 80), text, fontsize=10)
            y += 90
        doc.save(str(folder / name))
        doc.close()


class FakeTokenizer:
    """Splits into words and spaces and remembers them, so decode() is exact."""

    unk_token_id, eos_token_id, pad_token_id = 0, 1, 2

    def __init__(self):
        self.words = ["<unk>", "<eos>", "<pad>", "Yes", "No"]
        self.ids = {w: i for i, w in enumerate(self.words)}

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in re.findall(r"\s+|[^\s]+", text):
            if w not in self.ids:
                self.ids[w] = len(self.words)
                self.words.append(w)
            out.append(self.ids[w])
        return out

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, self.unk_token_id)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.words[int(i)] for i in ids if not skip_special_tokens or int(i) > 2)

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
        return "".join(f"<{m['role']}>\n{m['content']}\n" for m in msgs) + "<assistant>\n"

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = self.encode(text)
        if return_tensors == "pt":
            return _Batch(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long))
        return {"input_ids": ids}


class _Batch(dict):
    def to(self, device):
        return self


def _content_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}


class FakeModel:
    """Scripted replies; `prompts` records every generation prompt it was given."""

    device = torch.device("cpu")
    generation_config = SimpleNamespace(eos_token_id=1)

    def __init__(self, tok):
        self.tok, self.prompts, self.graded = tok, [], []

    def get_output_embeddings(self):
        weight = torch.zeros(5, 2)
        weight[3, 0] = weight[4, 1] = 1.0   # hidden state = (logit of Yes, logit of No)
        return SimpleNamespace(weight=weight)

    def model(self, input_ids, attention_mask, use_cache):
        """P(Yes) grows with the words a passage shares with the question."""
        hidden = torch.zeros(*input_ids.shape, 2)
        for r in range(len(input_ids)):
            text = self.tok.decode(input_ids[r][attention_mask[r] == 1])
            self.graded.append(text)
            question, passage = re.search(r"Question: (.*?)\n\nPassage(.*)\n\nDoes this", text, re.S).groups()
            hidden[r, :, 0] = 1.5 * len(_content_words(question) & _content_words(passage)) - 4.0
        return SimpleNamespace(last_hidden_state=hidden)

    def generate(self, input_ids, **kw):
        prompt = self.tok.decode(input_ids[0])
        self.prompts.append(prompt)
        reply = self.tok.encode(self.reply(prompt))
        return torch.cat([input_ids, torch.tensor([reply])], dim=1)

    def reply(self, prompt):
        if "You label the field" in prompt:
            return "AI"
        if "expert technical writer" in prompt:
            return "The document describes the quantity in question. " + prompt.split("Question: ")[1].split("\n")[0]
        if "You extract the arithmetic" in prompt:
            return "CALC: 12 * 8 * 5 = 4,800" if "= 4,800" in prompt else "NONE"
        if "A calculator re-computed" in prompt:
            return "The volume of the cooling hall is 12 × 8 × 5 = 480 m³."
        if "does not commit to an answer" in prompt:
            return ("The cold trap that collects the tritium released from the lithium loop operates at 200 degrees, "
                    "because the solubility of the impurity falls quickly as the lithium temperature decreases.")
        question = prompt.split("Question: ")[1].split("\n")[0]
        if question == Q_VOLUME:
            return "The volume of the cooling hall is 12 × 8 × 5 = 4,800 m³."
        if question == Q_REFUSED:
            return "The excerpts do not contain the operating temperature of the cold trap."
        sentences = re.split(r"(?<=\.)\s+", prompt.split("Reference excerpts:")[-1])
        return max(sentences, key=lambda s: len(_content_words(s) & _content_words(question)))
