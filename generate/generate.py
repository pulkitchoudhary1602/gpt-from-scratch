import torch

from config import GPTConfig
from model.gpt import GPT
from data.tokenizer import encode, decode

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = GPTConfig()
    model = GPT(config).to(device)

    checkpoint = torch.load(
    "checkpoints/best.pt",
    map_location=device
    )

    model.load_state_dict(checkpoint["model"])

    model.eval()

    prompt = "To be"

    tokens = encode(prompt)

    x = torch.tensor(
        tokens,
        dtype=torch.long,
        device=device
    )

    x = x.unsqueeze(0)

    max_new_tokens = 200
    temperature = 1.0
    top_k = 40

    with torch.no_grad():

        for _ in range(max_new_tokens):

            x_cond = x[:, -config.context_len:]

            logits, _ = model(x_cond)

            logits = logits[:, -1, :]

            logits = logits / temperature

            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, [-1]]] = float("-inf")

            probs = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            x = torch.cat((x, next_token), dim=1)

        generated_tokens = x[0].tolist()

        generated_text = decode(generated_tokens)

        print(generated_text)


