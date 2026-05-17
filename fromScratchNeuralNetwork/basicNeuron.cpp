#include <iostream>
#include <cmath>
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
            os << "ActiveReLu output matrix: \n";
            os << ld.getOutput();
            os << std::endl;

            return os;
        }

};


class ActiveSoftmax{
     private:
        MatrixXf output;
    public:
        ActiveSoftmax(){
            output = MatrixXf::Zero(1,1);
        }

        const MatrixXf& getOutput() const {
            return output;
        }

        void forward(MatrixXf inputs){
            
            MatrixXf output(inputs.rows(), inputs.cols());

            for (int i = 0; i < inputs.rows(); ++i) {
                auto row = inputs.row(i);
                auto maxCoeff = row.maxCoeff();

                Eigen::Array<float, 1, Eigen::Dynamic> exp_row = (row.array() - maxCoeff).exp();
                float sum = exp_row.sum();

                output.row(i) = (exp_row / sum).matrix();
            }
        }

        friend std::ostream& operator<<(std::ostream& os, const ActiveSoftmax& ld){
            os << "ActiveSoftmax output matrix: \n";
            os << ld.getOutput();
            os << std::endl;

            return os;
        }
};

template<typename Derived>
auto applyEulerExp(Eigen::MatrixBase<Derived>& m){
    using Scalar = typename Derived::Scalar;
    return m.unaryExpr([](Scalar x) {
        return std::exp(x); 
    }).eval();
}

template<typename Derived>
auto softmax(Eigen::MatrixBase<Derived>& m){
    using Scalar = typename Derived::Scalar;
    using Plain  = typename Derived::PlainObject;

    Plain result(m.rows(), m.cols());

    for (int i = 0; i < m.rows(); ++i) {
        auto row = m.row(i);
        Scalar maxCoeff = row.maxCoeff();

        Eigen::Array<Scalar, 1, Eigen::Dynamic> exp_row = (row.array() - maxCoeff).exp();
        Scalar sum = exp_row.sum();

        result.row(i) = (exp_row / sum).matrix();
    }
    return result;
}




int main(){
    MatrixXf X(3, 2);
    X << 1, 2, 3, 2.5, 2, 5, -1, 2, -1.5, 2.7, 3.3, -0.8; 

    auto n = softmax(X);
;
    std::cout << "apply Euler:\n" << n << std::endl;
    // LayerDense l1(4, 5);
    // LayerDense l2(5, 2);
    // ActiveReLu ar;

    // l1.forward(X);
    // std::cout << "l1:\n" << l1 << std::endl;
    // ar.forward(l1.getOutput());
    // std::cout << "l1 output after :\n" << ar << std::endl;
    // l2.forward(ar.getOutput());
    // std::cout << "l2:\n" << l2 << std::endl;
}