import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.index = faiss.read_index("/artifacts/index.faiss")

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if not np.isfinite(vector).all():
                error = pb_utils.TritonError("EMBEDDING must be finite", pb_utils.TritonError.INVALID_ARG)
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            _, ids = self.index.search(vector[None, :], 5)
            tensor = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses
