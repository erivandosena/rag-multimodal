from rag_livro.chat import answer_question


def main() -> None:
    print("Chat pronto. Digite sua pergunta. Digite sair para encerrar.")
    while True:
        question = input("\nPergunta: ").strip()
        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit"}:
            break

        result = answer_question(question)

        print("\nResposta:\n")
        print(result["answer"])

        if result["pages"]:
            print(f"\nPáginas recuperadas: {', '.join(str(p) for p in result['pages'])}")

        print(f"\nModo de resposta: {result['answer_mode']}")


if __name__ == "__main__":
    main()