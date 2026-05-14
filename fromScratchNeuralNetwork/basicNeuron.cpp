#include <iostream>
#include <Eigen/Dense>


using Eigen::MatrixXf;

class LayerDense{
    private:
        MatrixXf weights;
        MatrixXf biases;
        MatrixXf output;

    public:
        LayerDense(int nInput, int nNeuron){
            weights = 0.10f * MatrixXf::Random(nInput, nNeuron);
            biases = (MatrixXf::Random(1, nNeuron).array() + 1.0);
            output = MatrixXf::Zero(1,1);
        }

        void forward(MatrixXf inputs){
            output = (inputs * weights).rowwise() + biases.row(0);
        }
        
        const MatrixXf& getWeights() const {
            return weights;
        }

        const MatrixXf& getBiases() const {
            return biases;
        }

        const MatrixXf& getOutput() const {
            return output;
        }

        friend std::ostream& operator<<(std::ostream& os, const LayerDense& ld){
            os << "weights matrix: \n";
            os << ld.getWeights();
            os << std::endl;

            os << "biases matrix: \n";
            os << ld.getBiases();
            os << std::endl;

            os << "output matrix: \n";
            os << ld.getOutput();
            os << std::endl;

            return os;
        }

};

class ActiveReLu{
    private:
        MatrixXf output;
    public:
        ActiveReLu(){
            output = MatrixXf::Zero(1,1);
        }

        const MatrixXf& getOutput() const {
            return output;
        }

        void forward(MatrixXf inputs){
            output = inputs.cwiseMax(0);
        }

        friend std::ostream& operator<<(std::ostream& os, const ActiveReLu& ld){
            os << "output matrix: \n";
            os << ld.getOutput();
            os << std::endl;

            return os;
        }

};

int main(){
    MatrixXf X(3, 4);
    X << 1, 2, 3, 2.5, 2, 5, -1, 2, -1.5, 2.7, 3.3, -0.8; 
    LayerDense l1(4, 5);
    LayerDense l2(5, 2);
    ActiveReLu ar;

    l1.forward(X);
    std::cout << "l1:\n" << l1 << std::endl;
    ar.forward(l1.getOutput());
    std::cout << "l1 output after :\n" << ar << std::endl;
    l2.forward(ar.getOutput());
    std::cout << "l2:\n" << l2 << std::endl;
}