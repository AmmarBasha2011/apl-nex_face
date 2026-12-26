"""مولّد تلقائياً — مكتبة nex_face لـ APL.

مكتبة nex_face للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية nex_face، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

NEX_FACE_FUNCS = {
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون": "nex_face.face_recognition.face_recognizer.FaceRecognition",
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون_بريديكت": "nex_face.face_recognition.face_recognizer.FaceRecognition.predict",
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون_بريديكت_فروم_فيديو": "nex_face.face_recognition.face_recognizer.FaceRecognition.predict_from_video",
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون_حمّل_كنون_يمبيدينجس": "nex_face.face_recognition.face_recognizer.FaceRecognition.load_known_embeddings",
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون_حمّل_موديل": "nex_face.face_recognition.face_recognizer.FaceRecognition.load_model",
    "مكتبة_فاك_ريكوجنيتيون_فاك_ريكوجنيزير_فاك_ريكوجنيتيون_يوكليدين_ديستانك": "nex_face.face_recognition.face_recognizer.FaceRecognition.euclidean_distance",
    "مكتبة_فاك_يكستراكتيون_فاك_يكستراكتور_فاك_ديتيكتيون": "nex_face.face_extraction.face_extractor.FaceDetection",
    "مكتبة_فاك_يكستراكتيون_فاك_يكستراكتور_فاك_ديتيكتيون_بريديكت": "nex_face.face_extraction.face_extractor.FaceDetection.predict",
    "مكتبة_فاك_يكستراكتيون_فاك_يكستراكتور_فاك_ديتيكتيون_حدّث_موديل": "nex_face.face_extraction.face_extractor.FaceDetection.update_model",
    "مكتبة_فاك_يكستراكتيون_فاك_يكستراكتور_فاك_ديتيكتيون_حمّل_موديل": "nex_face.face_extraction.face_extractor.FaceDetection.load_model",
    "مكتبة_موديلس_ابك_أساس_ي_موديل_أساس_AI_موديل": "nex_face.models.abc.base_ai_model.BaseAIModel",
    "مكتبة_موديلس_ابك_أساس_ي_موديل_أساس_AI_موديل_بريديكت": "nex_face.models.abc.base_ai_model.BaseAIModel.predict",
    "مكتبة_موديلس_ابك_أساس_ي_موديل_أساس_AI_موديل_حدّث_موديل": "nex_face.models.abc.base_ai_model.BaseAIModel.update_model",
    "مكتبة_موديلس_ابك_أساس_ي_موديل_أساس_AI_موديل_حمّل_موديل": "nex_face.models.abc.base_ai_model.BaseAIModel.load_model",
    "مكتبة_موديلس_فاك_ديتيكتيون_نتيجة_موديل_فاك_ديتيكتيون_نتيجة": "nex_face.models.face_detection_result_model.FaceDetectionResult",
    "مكتبة_وتيلس_وتيلس_وتيلس": "nex_face.utils.utils.Utils",
    "مكتبة_وتيلس_وتيلس_وتيلس_كروب_فروم_يماج": "nex_face.utils.utils.Utils.crop_from_image",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_بريديكت_نيريست_كلوستير": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.predict_nearest_cluster",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_جلب_كلوستير_بروتوتيبيس": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.get_cluster_prototypes",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_جلب_كلوستير_طبّق": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.get_cluster_map",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_جلب_كلوستير_عدد": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.get_cluster_count",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_فيت_دبسكان": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.fit_dbscan",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_فيت_هدبسكان": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.fit_hdbscan",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_كوسين": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.cosine",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_كومبوت_بروتوتيبيس": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.compute_prototypes",
    "مكتبة_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يمبيدينج_كلوستيرينج_يوكليدين": "nex_face.embedding_clustering.embedding_clustering.EmbeddingClustering.euclidean",
    "مكتبة_يمبيدينج_يكستراكتيون_أساس_يمبيدينج_يكستراكتور_أساس_يمبيدينج_يكستراكتيون": "nex_face.embedding_extraction.base_embedding_extractor.BaseEmbeddingExtraction",
    "مكتبة_يمبيدينج_يكستراكتيون_أساس_يمبيدينج_يكستراكتور_أساس_يمبيدينج_يكستراكتيون_حمّل_يمبيدينجس": "nex_face.embedding_extraction.base_embedding_extractor.BaseEmbeddingExtraction.load_embeddings",
    "مكتبة_يمبيدينج_يكستراكتيون_أساس_يمبيدينج_يكستراكتور_أساس_يمبيدينج_يكستراكتيون_ساف_يمبيدينجس": "nex_face.embedding_extraction.base_embedding_extractor.BaseEmbeddingExtraction.save_embeddings",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_بريبروسيس_فاك": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.preprocess_face",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_حمّل_موديل": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.load_model",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_يكستراكت_يمبيدينج": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.extract_embedding",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_يكستراكت_يمبيدينجس_فروم_فولدير": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.extract_embeddings_from_folder",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_يكستراكت_يمبيدينجس_فروم_فيديو": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.extract_embeddings_from_video",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_يكستراكت_يمبيدينجس_فروم_يماج": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.extract_embeddings_from_image",
    "مكتبة_يمبيدينج_يكستراكتيون_يمبيدينج_يكستراكتور_يمبيدينج_يكستراكتيون_يكستراكت_يمبيدينجس_فروم_يماج_ويث_ويد": "nex_face.embedding_extraction.embedding_extractor.EmbeddingExtraction.extract_embeddings_from_image_with_uid",
}

NEX_FACE_CONSTS = {
}

IMPORT_MODULES = ['nex_face', 'nex_face.embedding_clustering.embedding_clustering', 'nex_face.embedding_extraction.base_embedding_extractor', 'nex_face.embedding_extraction.embedding_extractor', 'nex_face.face_extraction.face_extractor', 'nex_face.face_recognition.face_recognizer', 'nex_face.models.abc.base_ai_model', 'nex_face.models.face_detection_result_model', 'nex_face.utils.utils']
IMPORT_CHECK = r"(?<![\w.])(?:nex_face)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

NEX_FACE_HELP = [
    "# nex_face - مكتبة nex_face للغة APL",
]

_NEX_FACE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _nex_face_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in NEX_FACE_CONSTS:
        return NEX_FACE_CONSTS[word]
    if word in NEX_FACE_FUNCS:
        return NEX_FACE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def NEX_FACE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _NEX_FACE_TOKEN.sub(_nex_face_replace, text)
