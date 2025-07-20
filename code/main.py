from models import load_yolo_model, load_torchreid_model
from functions import *
from re_identification_auto import *


def main():
    while True:
        # Load models for YOLO and TorchReID
        model_yolo, device = load_yolo_model(yolo_weights_path="yolo11x.pt", device_str="cpu")
        model_torch, engine, datamanager = load_torchreid_model(device_str="cpu")

        print("=== Menu Frame Selector ===")
        print("\nChoose an option:")
        print("0: Quit")
        print("1: Extract image embeddings")
        print("2: Perform re-identification")
        print("3: Extract image embeddings")
        print("4: Display results")
        choice = input("Enter option number: ").strip()
        if choice == "0":
            break

        if choice == "1":
            # Frame IDs input for embedding extraction
            input_str = input("Enter frame identifiers (e.g., s018238, s018240): ")
            frame_ids = [f.strip() for f in input_str.split(",")]
            print(f"Selected frames: {frame_ids}")

            for frame_id in frame_ids:
                print(f"Processing image: {frame_id}")
                image_path = f"/Volumes/BOUNDED_BOX/Project/frame_UP_LEFT/{frame_id}.jpg"

                results = extract_person_embeddings(
                    image_path=image_path,
                    model_yolo=model_yolo,
                    model_reid=model_torch,
                    transform=datamanager.transform_tr,
                    device=device,
                    show=True
                )

                if not results:
                    print(f"No person detected in {frame_id}. Skipping.")
                    continue

                boxes_xyxy = [r["boxes_xyxy"] for r in results]
                embeddings = [r["embedding"] for r in results]
                confidences = [r["confidence"] for r in results]

                output_file = f"./results/{frame_id}.json"
                save_embeddings_to_json(frame_id, boxes_xyxy, embeddings, confidences, output_file)

        elif choice == "2":
            # Frame IDs input for re-identification
            input_str = input("Enter two frame identifiers for re-identification (e.g., s018238, s018240): ")
            frame_ids = [f.strip() for f in input_str.split(",")]

            if len(frame_ids) != 2:
                print("Error: you must enter exactly two identifiers.")
                continue

            print(f"Selected frames: {frame_ids}")

            all_embeddings = []
            for frame_id in frame_ids:
                json_path = f"./results/{frame_id}.json"
                try:
                    embeddings = load_embeddings_from_json(json_path)
                    all_embeddings.extend(embeddings)
                    print(f"{len(embeddings)} embeddings loaded from {json_path}")
                except FileNotFoundError:
                    print(f"File not found: {json_path}")
                    continue

            # Compute similarities and match IDs between the two images
            df_res = compute_similarities(frame_ids[0], frame_ids[1], all_embeddings)
            result = match_ids_between_images(df_res)
            print(result)

        elif choice == "3":
            input_str = input("Enter the starting frame identifier for automatic re-identification: ")
            start_frame_id = input_str.strip()
            re_identification_auto(start_frame_id, model_yolo, model_torch, datamanager, device)

        elif choice == "4":
            input_str = input("Enter the frame identifier to display results (e.g., s018238): ")
            frame_id = input_str.strip()
            display_detections(frame_id)
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()