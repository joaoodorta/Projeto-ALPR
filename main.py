import argparse
from pathlib import Path

import cv2

# Importa a biblioteca principal de reconhecimento de placas (ALPR)
from fast_alpr import ALPR
from fast_alpr.realtime import serve_realtime

# Definição dos caminhos de entrada e saída do sistema
INPUT_DIR = Path("assets/images")
OUTPUT_DIR = Path("assets/output")

# Extensões de arquivos válidas que o sistema consegue processar
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm", ".wmv"}


def process_image(alpr: ALPR, image_path: Path) -> None:
    """Carrega uma imagem discreta, detecta a placa e salva o resultado."""
    # Carrega a imagem do disco usando o OpenCV
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Falha ao carregar imagem: {image_path}")
        return

    # A mágica acontece aqui: a IA detecta as placas e desenha os retângulos/textos
    drawn = alpr.draw_predictions(frame)
    annotated_frame = drawn.image
    output_path = OUTPUT_DIR / image_path.name

    if annotated_frame is None:
        print(f"Nenhuma anotacao gerada para: {image_path}")
        return

    # Salva a imagem modificada na pasta de saída
    cv2.imwrite(str(output_path), annotated_frame)
    print(f"Imagem: {image_path} -> {output_path}")
    print(drawn.results)  # Exibe no terminal o texto das placas encontradas


def get_video_writer(
    output_path: Path,
    fps: float,
    frame_width: int,
    frame_height: int,
) -> cv2.VideoWriter:
    """Configura o objeto responsável por criar e salvar o novo arquivo de vídeo."""
    # Define o codec de vídeo (neste caso, MP4V para gerar arquivos .mp4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))


def process_video(alpr: ALPR, video_path: Path) -> None:
    """Lê um vídeo frame por frame, processa cada quadro e salva um novo vídeo anotado."""
    # Abre o arquivo de vídeo original
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Falha ao carregar video: {video_path}")
        return

    # Coleta metadados do vídeo original (FPS, largura, altura e total de frames)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # Valor padrão de segurança caso o OpenCV não consiga ler o FPS

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Prepara o arquivo onde o novo vídeo será gravado
    output_path = OUTPUT_DIR / f"{video_path.stem}_annotated.mp4"
    writer = get_video_writer(output_path, fps, frame_width, frame_height)

    if not writer.isOpened():
        print(f"Falha ao criar video de saida: {output_path}")
        capture.release()
        return

    processed_frames = 0
    detections = 0

    # Loop principal: processa o vídeo quadro por quadro (frame a frame)
    while True:
        success, frame = capture.read()
        if not success:
            break  # Fim do vídeo ou erro de leitura

        # Detecta e desenha a placa no frame atual
        drawn = alpr.draw_predictions(frame)
        # Grava o frame modificado no novo arquivo de vídeo
        writer.write(drawn.image)
        
        processed_frames += 1
        detections += len(drawn.results)

        # Exibe o progresso no terminal a cada 30 frames processados
        if processed_frames % 30 == 0:
            total = frame_count if frame_count > 0 else "?"
            print(f"Video {video_path.name}: {processed_frames}/{total} frames processados")

    # Fecha os arquivos e libera a memória do computador
    capture.release()
    writer.release()

    print(
        f"Video: {video_path} -> {output_path} "
        f"({processed_frames} frames, {detections} deteccoes)"
    )


def run_batch() -> None:
    """Gerencia o processamento em lote (massa) de todas as mídias da pasta."""
    # Inicializa os modelos de IA (YOLO para achar a placa, CCT para ler os caracteres)
    alpr = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
    )

    # Cria a pasta de saída caso ela ainda não exista
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Lista e ordena todos os arquivos válidos dentro da pasta de entrada
    media_paths = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    )

    if not media_paths:
        print(f"Nenhuma imagem ou video encontrado em: {INPUT_DIR}")
        return

    # Varre a lista de arquivos e decide se chama a função de imagem ou de vídeo
    for media_path in media_paths:
        suffix = media_path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            process_image(alpr, media_path)
        elif suffix in VIDEO_EXTENSIONS:
            process_video(alpr, media_path)


def build_parser() -> argparse.ArgumentParser:
    """Configura os comandos e argumentos que o script aceita pelo terminal."""
    parser = argparse.ArgumentParser(description="Fast ALPR")
    subparsers = parser.add_subparsers(dest="command")

    # Comando 1: 'batch' (processar arquivos locais em massa)
    subparsers.add_parser("batch", help="Processa imagens e videos em assets/images")

    # Comando 2: 'realtime' (abre o servidor para usar a câmera do celular)
    realtime = subparsers.add_parser("realtime", help="Le placas pela camera do celular")
    realtime.add_argument("--host", default="0.0.0.0")
    realtime.add_argument("--port", type=int, default=8000)
    realtime.add_argument(
        "--detector-model",
        default="yolo-v9-t-384-license-plate-end2end",
    )
    realtime.add_argument("--ocr-model", default="cct-xs-v2-global-model")
    # Parâmetros para criptografia SSL/HTTPS (obrigatório em muitos celulares para liberar a câmera)
    realtime.add_argument("--cert-file", default=None)
    realtime.add_argument("--key-file", default=None)

    return parser


def main() -> None:
    """Ponto de entrada principal do programa."""
    parser = build_parser()
    args = parser.parse_args()

    # Verifica qual comando o usuário digitou no terminal
    if args.command == "realtime":
        serve_realtime(args)  # Inicia o servidor web de tempo real
        return

    # Se não digitou 'realtime', o padrão é rodar o processamento em lote
    run_batch()


if __name__ == "__main__":
    main()